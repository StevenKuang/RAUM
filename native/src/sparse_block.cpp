// CPU sparse solver extracted without changing Estimator's solve/update formulas.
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

      auto As_acc = As_cpu.accessor<double,3>();
      auto ii_acc = ii_cpu.accessor<long,1>();
      auto jj_acc = jj_cpu.accessor<long,1>();

      std::vector<T> tripletList;
      for (int n=0; n<ii.size(0); n++) {
        const int i = ii_acc[n];
        const int j = jj_acc[n];

        if (i >= 0 && j >= 0) {
          for (int k=0; k<M; k++) {
            for (int l=0; l<M; l++) {
              double val = As_acc[n][k][l];
              tripletList.push_back(T(M*i + k, M*j + l, val));
            }
          }
        }
      }
      A.setFromTriplets(tripletList.begin(), tripletList.end());
    }

    void update_rhs(torch::Tensor bs, torch::Tensor ii) {
      auto bs_cpu = bs.to(torch::kCPU).to(torch::kFloat64);
      auto ii_cpu = ii.to(torch::kCPU).to(torch::kInt64);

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

      torch::Tensor dx;

      Eigen::SparseMatrix<double> L(A);
      L.diagonal().array() += ep + lm * L.diagonal().array();
      // BUG: sparse diagonal() only touches existing entries; zero-padded scale
      // rows/cols (from IMU Schur pad7) may be absent from sparse structure,
      // so += ep is silently a no-op there, leaving zero diagonal -> LLT fails.
      // FIX: use coeffRef to insert missing diagonal entries before damping. # but too slow!!, so anyway keep using diagonal(), but will give a very small value to the 0 entries in python part
      // for (int i = 0; i < N * M; i++) {
      //   L.coeffRef(i, i) += ep + lm * A.coeff(i, i);
      // }

      Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> solver;
      solver.compute(L);

      if (solver.info() == Eigen::Success) {
        Eigen::VectorXd x = solver.solve(b);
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
