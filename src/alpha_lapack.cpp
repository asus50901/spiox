// alpha_lapack.cpp -- the LAPACK calls of alpha_cache.cpp, in a translation unit without RcppArmadillo so that R's
// declarations (with the Fortran character-length arguments, USE_FC_LEN_T) do not clash with Armadillo's.
#define USE_FC_LEN_T
#include <R_ext/RS.h>
#include <R_ext/Lapack.h>
#ifndef FCONE
#define FCONE
#endif

// A (k x k, column-major; lower triangle read) is overwritten by Q, where A = Q T Q^T and T = tridiag(d, e)
// (d: k diagonal entries, e: k - 1 sub-diagonal entries). tau: k - 1, work: lwork. Returns LAPACK's info.
int alpha_tridiag(int k, double* A, double* d, double* e, double* tau, double* work, int lwork){
  char uplo = 'L';
  int info = 0;
  F77_CALL(dsytrd)(&uplo, &k, A, &k, d, e, tau, work, &lwork, &info FCONE);
  if(info == 0) F77_CALL(dorgtr)(&uplo, &k, A, &k, tau, work, &lwork, &info FCONE);
  return info;
}
