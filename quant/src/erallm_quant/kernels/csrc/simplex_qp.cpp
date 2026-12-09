
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <vector>

static void proj_simplex(const double* v, double* w, int K, double* u, double* cs) {
  for (int i = 0; i < K; ++i) u[i] = v[i];
  std::sort(u, u + K, [](double a, double b) { return a > b; });
  double acc = 0.0;
  for (int i = 0; i < K; ++i) {
    acc += u[i];
    cs[i] = acc - 1.0;
  }
  int rho = -1;
  for (int i = 0; i < K; ++i) {
    if (u[i] - cs[i] / (double)(i + 1) > 0.0) rho = i;
  }
  double theta = (rho >= 0) ? cs[rho] / (double)(rho + 1) : 0.0;
  double s = 0.0;
  for (int i = 0; i < K; ++i) {
    w[i] = std::max(v[i] - theta, 0.0);
    s += w[i];
  }
  if (s > 0.0) {
    for (int i = 0; i < K; ++i) w[i] /= s;
  } else {
    for (int i = 0; i < K; ++i) w[i] = 1.0 / (double)K;
  }
}

torch::Tensor simplex_qp_batch(torch::Tensor Ms_n, torch::Tensor lip, int64_t max_iter,
                               double tol) {
  TORCH_CHECK(Ms_n.dtype() == torch::kFloat64 && lip.dtype() == torch::kFloat64);
  auto M = Ms_n.contiguous();
  auto L = lip.contiguous();
  const int64_t P = M.size(0);
  const int K = (int)M.size(1);
  auto X = torch::zeros({P, K}, M.options());
  const double* Mp = M.data_ptr<double>();
  const double* Lp = L.data_ptr<double>();
  double* Xp = X.data_ptr<double>();
#pragma omp parallel for schedule(dynamic, 4)
  for (int64_t p = 0; p < P; ++p) {
    const double* Mm = Mp + p * (int64_t)K * K;
    double* xo = Xp + p * K;
    if (K == 1) {
      xo[0] = 1.0;
      continue;
    }
    std::vector<double> x(K, 0.0), y(K), xn(K), g(K), v(K), u(K), cs(K);
    const double step = 1.0 / (2.0 * Lp[p]);
    int best_k = 0;
    for (int i = 1; i < K; ++i)
      if (Mm[i * K + i] < Mm[best_k * K + best_k]) best_k = i;
    x[best_k] = 1.0;
    y = x;
    double t = 1.0;
    for (int64_t it = 0; it < max_iter; ++it) {
      for (int i = 0; i < K; ++i) {
        double a = 0.0;
        for (int j = 0; j < K; ++j) a += Mm[i * K + j] * y[j];
        g[i] = 2.0 * a;
      }
      for (int i = 0; i < K; ++i) v[i] = y[i] - step * g[i];
      proj_simplex(v.data(), xn.data(), K, u.data(), cs.data());
      double dd = 0.0;
      for (int i = 0; i < K; ++i) dd += (y[i] - xn[i]) * (xn[i] - x[i]);
      if (dd > 0.0) {
        t = 1.0;
        y = xn;
      } else {
        double tn = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));
        double c = (t - 1.0) / tn;
        for (int i = 0; i < K; ++i) y[i] = xn[i] + c * (xn[i] - x[i]);
        t = tn;
      }
      x = xn;
      double xg = 0.0, gmin = 0.0;
      for (int i = 0; i < K; ++i) {
        double a = 0.0;
        for (int j = 0; j < K; ++j) a += Mm[i * K + j] * x[j];
        xg += x[i] * a;
        if (i == 0 || a < gmin) gmin = a;
      }
      if (xg - gmin <= tol) break;
    }
    for (int i = 0; i < K; ++i) xo[i] = x[i];
  }
  return X;
}
