// alpha_cache.cpp -- see alpha_cache.h
#include "alpha_cache.h"

namespace {

bool has_duplicate(const arma::mat& X, const arma::uvec& px, arma::uword ch){
  const int k = px.n_elem, dd = X.n_cols;
  auto same = [&](arma::uword a, arma::uword b){
    for(int t = 0; t < dd; t++) if(X(a, t) != X(b, t)) return false;
    return true;
  };
  for(int a = 0; a < k; a++){
    if(same(px(a), ch)) return true;
    for(int b = a + 1; b < k; b++) if(same(px(a), px(b))) return true;
  }
  return false;
}

// y = (T_g + gamma I)^-1 w_g by LDL^T of the tridiagonal, b = Q_g y. Returns w_g^T y, or NaN if T_g + gamma I is not
// numerically positive definite. dv, l, y: workspaces of length k.
inline double block_weights(const AlphaCache& ac, int g, int k, double gam, double* b, double* dv, double* l, double* y){
  const double* d = ac.d.colptr(g);
  const double* e = ac.e.colptr(g);
  const double* w = ac.w.colptr(g);
  dv[0] = d[0] + gam;
  if(!(dv[0] > 0.0)) return arma::datum::nan;
  y[0] = w[0];
  for(int i = 1; i < k; i++){
    l[i] = e[i - 1] / dv[i - 1];
    dv[i] = d[i] + gam - l[i] * e[i - 1];
    if(!(dv[i] > 0.0)) return arma::datum::nan;
    y[i] = w[i] - l[i] * y[i - 1];
  }
  y[k - 1] /= dv[k - 1];
  for(int i = k - 2; i >= 0; i--) y[i] = y[i] / dv[i] - l[i + 1] * y[i + 1];
  double s2 = 0.0;
  for(int i = 0; i < k; i++) s2 += w[i] * y[i];
  const double* Qg = ac.Q.colptr(g);
  for(int r = 0; r < k; r++) b[r] = 0.0;
  for(int c = 0; c < k; c++){
    const double yc = y[c];
    const double* qc = Qg + (size_t) c * k;
    for(int r = 0; r < k; r++) b[r] += qc[r] * yc;
  }
  return s2;
}

// conditional sd of a child given its k parents at nugget proportion alpha (s = variance)
inline double cond_sd(double s, double alpha, double s2){
  const double v = s * (1.0 - (1.0 - alpha) * s2);
  return v > 0.0 ? std::sqrt(v) : arma::datum::nan;
}

// weights and conditional sd of every block, for each alpha (one pass over the cache)
void all_block_weights(const AlphaCache& ac, const std::vector<double>& alphas, arma::cube& Bw, arma::mat& sR, int nth){
  const int G = ac.kg.n_elem, kmax = std::max(1, ac.kmax), T = alphas.size();
  const double s = ac.theta(1);
  Bw.set_size(kmax, G, T);
  sR.set_size(G, T);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
  {
    std::vector<double> ws(3 * kmax);
    double *dv = ws.data(), *l = dv + kmax, *y = l + kmax;
#ifdef _OPENMP
#pragma omp for
#endif
    for(int g = 0; g < G; g++){
      const int k = ac.kg(g);
      for(int t = 0; t < T; t++){
        if(k == 0){ sR(g, t) = std::sqrt(s); continue; }
        const double a = alphas[t];
        const double s2 = block_weights(ac, g, k, a / (1.0 - a), Bw.slice_colptr(t, g), dv, l, y);
        sR(g, t) = cond_sd(s, a, s2);
      }
    }
  }
}

}

int alpha_cache_build(AlphaCache& ac, const DagGP& dg, const arma::vec& theta, int nth){
  const int G = dg.dag_cache.n_elem;
  int kmax = 0;
  for(int g = 0; g < G; g++) kmax = std::max(kmax, (int) dg.dag_cache(g).n_elem);
  ac.theta = theta;
  ac.kmax = kmax;
  ac.kg.set_size(G);
  ac.Q.set_size((arma::uword) std::max(1, kmax * kmax), G);
  ac.d.zeros(std::max(1, kmax), G);
  ac.e.zeros(std::max(1, kmax), G);
  ac.w.zeros(std::max(1, kmax), G);
  arma::vec th0 = theta;
  th0(1) = 1.0;                                    // unit variance, no nugget: the correlation C
  th0(3) = 0.0;
  arma::uvec status(G, arma::fill::zeros);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
  {
    const int lwork = std::max(1, 64 * kmax);
    std::vector<double> work(lwork), tau(std::max(1, kmax));
    arma::uvec ch(1);
#ifdef _OPENMP
#pragma omp for
#endif
    for(int g = 0; g < G; g++){
      const arma::uvec& px = dg.dag_cache(g);
      int k = px.n_elem;
      ac.kg(g) = k;
      if(k == 0) continue;
      ch(0) = dg.gridded ? dg.child_cache(g) : (arma::uword) g;
      try {
        if(has_duplicate(dg.coords, px, ch(0))){ status(g) = 2; continue; }
        arma::mat A = Correlationf(dg.coords, px, px, th0, dg.bessel_ws, dg.matern, true);
        const arma::mat c = Correlationf(dg.coords, px, ch, th0, dg.bessel_ws, dg.matern, false);
        if(alpha_tridiag(k, A.memptr(), ac.d.colptr(g), ac.e.colptr(g), tau.data(), work.data(), lwork) != 0){
          status(g) = 1;
          continue;
        }
        std::copy(A.memptr(), A.memptr() + (size_t) k * k, ac.Q.colptr(g));
        double* wg = ac.w.colptr(g);
        for(int r = 0; r < k; r++){
          double sum = 0.0;
          for(int t = 0; t < k; t++) sum += A(t, r) * c(t, 0);
          wg[r] = sum;                             // Q^T c
        }
      } catch (...) {
        status(g) = 1;
      }
    }
  }
  if(arma::any(status == 2)) return 2;
  return arma::any(status) ? 1 : 0;
}

void alpha_cache_apply(const AlphaCache& ac, const DagGP& dg, std::vector<AlphaJob>& jobs, int nth){
  const int nr = dg.nr, kmax = std::max(1, ac.kmax), T = jobs.size();
  if(T == 0) return;
  const double s = ac.theta(1);
  std::vector<double> alphas(T);
  for(int t = 0; t < T; t++){ alphas[t] = jobs[t].alpha; jobs[t].ld = 0.0; }
  // gridded: a block serves many rows, so its weights are computed once
  arma::cube Bw;
  arma::mat sR;
  if(dg.gridded) all_block_weights(ac, alphas, Bw, sR, nth);
  arma::mat lrow(nr, T);                           // per-row log det terms, summed in row order (reproducible)
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
  {
    std::vector<double> ws(4 * kmax);
    double *b = ws.data(), *dv = b + kmax, *l = dv + kmax, *y = l + kmax;
#ifdef _OPENMP
#pragma omp for
#endif
    for(int i = 0; i < nr; i++){
      const int g = dg.cache_map(i, 1);
      const int k = ac.kg(g);
      const arma::uvec& px = dg.gridded ? dg.dag(i) : dg.dag_cache(g);
      for(int t = 0; t < T; t++){
        const double* bb = b;
        double sr;
        if(k == 0){
          sr = std::sqrt(s);
        } else if(dg.gridded){
          bb = Bw.slice_colptr(t, g);
          sr = sR(g, t);
        } else {
          const double a = alphas[t];
          sr = cond_sd(s, a, block_weights(ac, g, k, a / (1.0 - a), b, dv, l, y));
        }
        const AlphaJob& jb = jobs[t];
        for(int c = 0; c < jb.nc; c++){
          const double* A = jb.A + (size_t) c * nr;
          double acc = A[i];
          for(int r = 0; r < k; r++) acc -= bb[r] * A[px(r)];
          jb.out[(size_t) c * nr + i] = acc / sr;
        }
        lrow(i, t) = -2.0 * std::log(sr);
      }
    }
  }
  for(int t = 0; t < T; t++) jobs[t].ld = arma::accu(lrow.col(t));
}

bool alpha_cache_set(const AlphaCache& ac, const std::vector<DagGP*>& dgs, const std::vector<double>& alphas, int nth){
  const int T = dgs.size();
  if(T == 0) return true;
  const DagGP& d0 = *dgs[0];
  const int nr = d0.nr;
  arma::cube Bw;
  arma::mat sR;
  all_block_weights(ac, alphas, Bw, sR, nth);
  if(!sR.is_finite()) return false;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nth)
#endif
  for(int i = 0; i < nr; i++){
    const int g = d0.cache_map(i, 1);
    const int k = ac.kg(g);
    for(int t = 0; t < T; t++){
      DagGP& dg = *dgs[t];
      const double sr = sR(g, t);
      const double* b = Bw.slice_colptr(t, g);
      dg.sqrtR(i) = sr;
      dg.h(i).set_size(k);
      dg.hrows(i).set_size(k + 1);
      dg.hrows(i)(0) = 1.0 / sr;
      for(int r = 0; r < k; r++){
        dg.h(i)(r) = b[r];
        dg.hrows(i)(r + 1) = -b[r] / sr;
      }
    }
  }
  for(int t = 0; t < T; t++){
    DagGP& dg = *dgs[t];
    dg.theta = ac.theta;
    dg.theta(3) = alphas[t];
    dg.precision_logdeterminant = -2.0 * arma::accu(arma::log(dg.sqrtR));
    dg.build_operators();                          // CSR and H_eigen values, in place
  }
  return true;
}
