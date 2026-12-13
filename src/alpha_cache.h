#ifndef SPIOX_ALPHA_CACHE
#define SPIOX_ALPHA_CACHE

// alpha_cache.h -- Vecchia factors at many nugget proportions (alpha) for fixed spatial parameters.
//
// At distinct locations the IOX margin is K = s ((1 - alpha) C + alpha I), C the unit-variance spatial correlation.
// For the parent block N of a child, C_NN = P = Q T Q^T (T tridiagonal; one LAPACK dsytrd + dorgtr per block at fixed
// spatial parameters) and w = Q^T c_N. With gamma = alpha / (1 - alpha) and y = (T + gamma I)^-1 w (O(k)):
//   kriging weights        b = (P + gamma I)^-1 c_N = Q y                   O(k^2)
//   conditional variance   d = s (1 - (1 - alpha) w^T y)
// so every outcome of a cluster gets its Vecchia factor from the cluster's cache and its own alpha, without new
// correlation blocks or factorisations. Blocks are the DagGP's dag_cache entries: one per row (non-gridded) or one
// per grid exemplar (gridded). Memory: k_max^2 doubles per block.

#include "daggp.h"
#include <vector>

struct AlphaCache {
  arma::vec theta;          // spatial parameters the cache was built at (theta(3), alpha, is not used)
  int kmax = 0;
  arma::uvec kg;            // parents per block
  arma::mat Q;              // kmax^2 x G: Q_g, column-major with leading dimension k_g
  arma::mat d, e, w;        // kmax x G: diagonal and sub-diagonal of T_g, and w_g = Q_g^T c_g
};

// One application of H(alpha): out = H(alpha) A for an n x nc column-major A; ld = log det(H^T H), the DagGP's
// precision_logdeterminant (NaN if some conditional variance is not positive).
struct AlphaJob {
  double alpha;
  const double* A;
  int nc;
  double* out;
  double ld;
};

// LAPACK dsytrd + dorgtr (alpha_lapack.cpp): A (k x k) <- Q with A = Q T Q^T, T = tridiag(d, e). Returns info.
int alpha_tridiag(int k, double* A, double* d, double* e, double* tau, double* work, int lwork);

// 0: ok; 1: a block failed; 2: duplicated coordinates within a block (K does not have the form above there)
int alpha_cache_build(AlphaCache& ac, const DagGP& dg, const arma::vec& theta, int nth);

// all jobs in one pass over the cache (dg supplies the DAG and coordinates)
void alpha_cache_apply(const AlphaCache& ac, const DagGP& dg, std::vector<AlphaJob>& jobs, int nth);

// *dgs[t] <- the Vecchia factor at (ac.theta, alphas[t]), as update_theta would build it (up to rounding); the
// operators' values are refreshed in place (DagGP::build_operators). Returns false, writing nothing, if some conditional
// variance is not positive.
bool alpha_cache_set(const AlphaCache& ac, const std::vector<DagGP*>& dgs, const std::vector<double>& alphas, int nth);

#endif
