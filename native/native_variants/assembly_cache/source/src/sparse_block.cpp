// CPU sparse solver extracted without changing Estimator's solve/update formulas.
#include "native_cost_profile.h" // NATIVE_COST_PROFILE_INSERTION
#include "triplet_reserve.h" // TRIPLET_RESERVE_INSERTION
#include "cache_assembly_api.h" // EXACT_CACHE_INSERTION
#include "sparse_block.h"
#include <ATen/ops/from_blob.h>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <vector>
using T = Eigen::Triplet<double>;
struct SparseBlock::Impl {
  public:

    Eigen::SparseMatrix<double> A;
    Eigen::VectorX<double> b;

    Impl(int N, int M) : N(N), M(M) {
      A = Eigen::SparseMatrix<double>(N*M, N*M);
      b = Eigen::VectorXd::Zero(N*M);
    }

    Impl(Eigen::SparseMatrix<double> const& A, Eigen::VectorX<double> const& b,
        int N, int M) : A(A), b(b), N(N), M(M) {}

    void update_lhs(torch::Tensor As, torch::Tensor ii, torch::Tensor jj) {
      auto As_cpu = As.to(torch::kCPU).to(torch::kFloat64);
      auto ii_cpu = ii.to(torch::kCPU).to(torch::kInt64);
      auto jj_cpu = jj.to(torch::kCPU).to(torch::kInt64);
      A = native_cache::assemble(As_cpu, ii_cpu, jj_cpu, N, M);
    }

    void update_rhs(torch::Tensor bs, torch::Tensor ii) {
  native_cost::Scope cost_update_rhs_0("sparse_update_rhs_D2H_and_dtype","transfer_D2H_and_dtype",true); // NATIVE_COST_PROFILE_INSERTION
      cost_update_rhs_0.transfer((bs.is_cuda()?bs.numel()*bs.element_size():0)+(ii.is_cuda()?ii.numel()*ii.element_size():0)); // NATIVE_COST_PROFILE_INSERTION
      auto bs_cpu = bs.to(torch::kCPU).to(torch::kFloat64);
      auto ii_cpu = ii.to(torch::kCPU).to(torch::kInt64);

  cost_update_rhs_0.finish(); // NATIVE_COST_PROFILE_INSERTION
  native_cost::Scope cost_update_rhs_1("sparse_update_rhs_assembly","cpu_sparse_assembly",false); // NATIVE_COST_PROFILE_INSERTION
      auto bs_acc = bs_cpu.accessor<double,2>();
      auto ii_acc = ii_cpu.accessor<long,1>();

      for (int n=0; n<ii.size(0); n++) {
        const int i = ii_acc[n];
        if (i >= 0) {
          for (int j=0; j<M; j++) {
            b(i*M + j) += bs_acc[n][j];
          }
        }
      }
    }

    Impl operator-(const Impl& S) {
      native_cost::Scope cost_subtract("sparse_subtraction","cpu_sparse_assembly"); // NATIVE_COST_PROFILE_INSERTION
      return Impl(A - S.A, b - S.b, N, M);
    }

    std::tuple<torch::Tensor, torch::Tensor> get_dense() {
      Eigen::MatrixXd Ad = Eigen::MatrixXd(A);

      torch::Tensor H = torch::from_blob(Ad.data(), {N*M, N*M}, torch::TensorOptions()
        .dtype(torch::kFloat64)).to(torch::kCUDA).to(torch::kFloat32);

      torch::Tensor v = torch::from_blob(b.data(), {N*M, 1}, torch::TensorOptions()
        .dtype(torch::kFloat64)).to(torch::kCUDA).to(torch::kFloat32);

      return std::make_tuple(H, v);

    }

    torch::Tensor solve(const float lm=0.0001, const float ep=0.1) {

      native_cost::Scope cost_sparse_solve("sparse_solve","cpu_sparse_solve"); // NATIVE_COST_PROFILE_INSERTION
      native_cost::SolveGuard cost_solve_guard; // NATIVE_COST_PROFILE_INSERTION
      cost_sparse_solve.dimensions(A.rows(),A.nonZeros()); // NATIVE_COST_PROFILE_INSERTION
      torch::Tensor dx;

      native_cost::Scope cost_damp("sparse_copy_and_damping","cpu_damping"); // NATIVE_COST_PROFILE_INSERTION
      Eigen::SparseMatrix<double> L(A);
      L.diagonal().array() += ep + lm * L.diagonal().array();
      // BUG: sparse diagonal() only touches existing entries; zero-padded scale
      // rows/cols (from IMU Schur pad7) may be absent from sparse structure,
      // so += ep is silently a no-op there, leaving zero diagonal -> LLT fails.
      // FIX: use coeffRef to insert missing diagonal entries before damping. # but too slow!!, so anyway keep using diagonal(), but will give a very small value to the 0 entries in python part
      // for (int i = 0; i < N * M; i++) {
      //   L.coeffRef(i, i) += ep + lm * A.coeff(i, i);
      // }

      cost_damp.finish(); // NATIVE_COST_PROFILE_INSERTION
      native_cost::Scope cost_compute("eigen_compute","eigen_compute"); // NATIVE_COST_PROFILE_INSERTION
      Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> solver;
      solver.compute(L);
      native_cache::record_solver((int)solver.info(), N, M); // EXACT_CACHE_INSERTION

      cost_compute.status((int)solver.info()); // NATIVE_COST_PROFILE_INSERTION
      cost_compute.finish(); // NATIVE_COST_PROFILE_INSERTION
      cost_sparse_solve.status((int)solver.info()); // NATIVE_COST_PROFILE_INSERTION
      if (solver.info() == Eigen::Success) {
        native_cost::Scope cost_triangular("eigen_solve","eigen_solve"); // NATIVE_COST_PROFILE_INSERTION
        Eigen::VectorXd x = solver.solve(b);
        cost_triangular.status((int)solver.info(),(int)solver.info()); // NATIVE_COST_PROFILE_INSERTION
        cost_sparse_solve.status((int)solver.info(),(int)solver.info()); // NATIVE_COST_PROFILE_INSERTION
        cost_triangular.finish(); // NATIVE_COST_PROFILE_INSERTION
        native_cost::Scope cost_solution_copy("solution_H2D_and_dtype","transfer_H2D_and_dtype",true); // NATIVE_COST_PROFILE_INSERTION
        cost_solution_copy.transfer(x.size()*sizeof(double)); // NATIVE_COST_PROFILE_INSERTION
        dx = torch::from_blob(x.data(), {N, M}, torch::TensorOptions()
          .dtype(torch::kFloat64)).to(torch::kCUDA).to(torch::kFloat32);
      }
      else {
        // // Eigen::ComputationInfo: 1=NumericalIssue(not PD), 2=NoConvergence, 3=InvalidInput
        // const char* reason = (solver.info() == Eigen::NumericalIssue) ? "matrix not PD" :
        //                      (solver.info() == Eigen::NoConvergence)   ? "no convergence" :
        //                                                                  "invalid input";
        // printf("[PGBA] WARNING: SimplicialLLT factorization failed (info=%d, %s). "
        //        "Returning zero update.\n", (int)solver.info(), reason);
        // // Double-check: compute actual min eigenvalue to verify whether L is truly not PD
        // if (solver.info() == Eigen::NumericalIssue) {
        //   Eigen::MatrixXd Ldense(L);
        //   Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(Ldense, Eigen::EigenvaluesOnly);
        //   if (eig.info() == Eigen::Success) {
        //     printf("[PGBA]   L min_eigenvalue=%.6e  max_eigenvalue=%.6e  (size=%dx%d)\n",
        //            eig.eigenvalues()(0), eig.eigenvalues()(eig.eigenvalues().size()-1),
        //            (int)L.rows(), (int)L.cols());
        //   } else {
        //     printf("[PGBA]   SelfAdjointEigenSolver also failed (info=%d)\n", (int)eig.info());
        //   }
        // }
        native_cost::Scope cost_fallback("failed_compute_zero_update","fallback_device_allocation",true); // NATIVE_COST_PROFILE_INSERTION
        dx = torch::zeros({N, M}, torch::TensorOptions()
          .device(torch::kCUDA).dtype(torch::kFloat32));
      }

      return dx;
    }

  private:
    const int N;
    const int M;

};

SparseBlock::SparseBlock(int N, int M): impl(std::make_shared<Impl>(N, M)) {}
SparseBlock::SparseBlock(std::shared_ptr<Impl> value): impl(std::move(value)) {}
SparseBlock::SparseBlock(const SparseBlock& other): impl(std::make_shared<Impl>(*other.impl)) {}
SparseBlock& SparseBlock::operator=(const SparseBlock& other) {
  if (this != &other) impl = std::make_shared<Impl>(*other.impl);
  return *this;
}
void SparseBlock::update_lhs(torch::Tensor As, torch::Tensor ii, torch::Tensor jj) { impl->update_lhs(As, ii, jj); }
void SparseBlock::update_rhs(torch::Tensor bs, torch::Tensor ii) { impl->update_rhs(bs, ii); }
SparseBlock SparseBlock::operator-(const SparseBlock& other) const {
  return SparseBlock(std::make_shared<Impl>(*impl - *other.impl));
}
std::tuple<torch::Tensor, torch::Tensor> SparseBlock::get_dense() { return impl->get_dense(); }
torch::Tensor SparseBlock::solve(float lm, float ep) { return impl->solve(lm, ep); }
