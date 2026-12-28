// Python bindings stay in a host C++ translation unit, outside nvcc parsing.
#include <torch/csrc/utils/pybind.h>
std::vector<at::Tensor> uncertainty_step(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, float, float, float, float, bool);
std::vector<at::Tensor> uncertainty_step_atomic(
 at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,float,float,float,float,bool);
at::Tensor linear_gradient_test(at::Tensor,at::Tensor,at::Tensor,at::Tensor,bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("step", &uncertainty_step, "DROID-W affine update; skipped diagnostic losses return zero",
        py::arg("poses"), py::arg("disps"), py::arg("intrinsics"),
        py::arg("features"), py::arg("u"), py::arg("theta"),
        py::arg("ii"), py::arg("jj"), py::arg("gamma_data"), py::arg("gamma_prior"),
        py::arg("lr"), py::arg("weight_decay"), py::arg("collect_losses") = true);
  m.def("step_atomic", &uncertainty_step_atomic, "DROID-W affine update; skipped diagnostic losses return zero",
        py::arg("poses"), py::arg("disps"), py::arg("intrinsics"),
        py::arg("features"), py::arg("u"), py::arg("theta"),
        py::arg("ii"), py::arg("jj"), py::arg("gamma_data"), py::arg("gamma_prior"),
        py::arg("lr"), py::arg("weight_decay"), py::arg("collect_losses") = true);
  m.def("linear_gradient_test", &linear_gradient_test, py::arg("grad"), py::arg("features"), py::arg("logits"), py::arg("kx"), py::arg("atomic")=false);
}
