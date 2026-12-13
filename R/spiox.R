#' Fit GP-IOX models for multivariate spatial outcomes
#'
#' @description
#' Fits Gaussian Process with Inside-Out Cross-covariance (GP-IOX) for multivariate spatial data. 
#' The function supports two primary model formulations (Response or Latent) and two 
#' inference frameworks (Markov Chain Monte Carlo or Variational Inference). 
#' 
#' Internally, the function is highly automated: it detects regular spatial grids to 
#' optimize Vecchia Directed Acyclic Graph (DAG) construction, manages OpenMP and BLAS 
#' threading to prevent thread contention, and handles missing data appropriately 
#' based on the chosen inference method.
#'
#' @details
#' \strong{Key Capabilities:}
#' \itemize{
#'   \item \strong{Model Formulations:} Choose `method = "response"` for direct spatial modeling of the outcomes, or `method = "latent"` for spatial modeling of underlying latent factors.
#'   \item \strong{Inference Engines:} Choose `fit = "mcmc"` for full Bayesian inference via Markov Chain Monte Carlo, or `fit = "vi"` for Variational Inference.
#'   \item \strong{Missing Data Handling:} 
#'     \itemize{
#'       \item For `response` + `mcmc`: Automatically imputes missing values in `Y` during sampling and returns the posterior samples for missing indices.
#'       \item For `response` + `vi`: Automatically filters `Y`, `X`, and `coords` to complete cases (dropping rows with NAs) and issues a warning.
#'       \item For `latent` + `mcmc`: Automatically samples the latent effects at all locations. Returns all samples (including at NA locations).
#'       \item For `latent` + `vi`: Automatically finds the posterior mean at all locations. Optionally returns posterior predictive samples for the latent effects by using the `opts$vi_pred_smp` argument.
#'     }
#'   \item \strong{Grid Detection & DAG Optimization:} The function automatically checks if `coords` fall on a regular grid (within a machine-precision tolerance). If true, it optimizes the Vecchia DAG construction.
#'   \item \strong{Thread Management:} Safely sets BLAS threads to 1 when OpenMP multi-threading (`opts$num_threads`) is engaged to prevent explosive CPU contention.
#'   \item \strong{Prior on Sigma:} `method = "response"` uses the Jeffreys prior \eqn{p(\Sigma) \propto |\Sigma|^{-(q+1)/2}} (posterior \eqn{IW(V^\top V, n)} given the whitened residuals \eqn{V}). Unlike \eqn{IW(I, q)}, it does not pull each variance toward zero more strongly as \eqn{q} grows, which had biased the variance, range and nugget of long-range outcomes and spoiled the coverage of `Sigma` when `Theta` is estimated. `method = "latent"` keeps \eqn{\Sigma \sim IW(I, q)}: there \eqn{\Sigma} is a latent variance component next to the nugget, and the Jeffreys prior would give an improper posterior.
#' }
#'
#' @param Y Numeric matrix of responses with dimensions `n x q` (rows = locations, columns = outcomes). Can contain `NA` values (behavior depends on `method` and `fit`).
#' @param X Numeric design matrix with dimensions `n x p` (must have the same number of rows as `Y`).
#' @param coords Numeric matrix of spatial coordinates with dimensions `n x 2`.
#' @param m Integer. Vecchia neighbor size used to construct the DAG. Defaults to 15.
#' @param method Character. The model formulation: `"response"` or `"latent"`.
#' @param fit Character. The inference method: `"mcmc"` or `"vi"` or `"iwvi"`.
#' @param iter Integer. Number of MCMC iterations if `fit="mcmc"`. If `fit="vi"` or `fit="iwvi"`, this serves as the maximum number of iterations allowed. Defaults to 1000.
#' @param print_every Integer. Print progress every `print_every` iterations. Set to `0` for silent execution.
#' @param starting Character (`"auto"`) or named list of starting values. If `"auto"`, parameters are initialized internally using `autostart()`. If a list, omitted elements are initialized to standard defaults. 
#'   \itemize{
#'     \item `Beta`: numeric matrix `p x q` (starting regression coefficients, defaults to all `0`).
#'     \item `Sigma`: numeric matrix `q x q` (starting outcome covariance / coregionalization, defaults to `diag(q)`).
#'     \item `Theta`: numeric matrix `3 x q` with rows corresponding to spatial parameters `phi`, `nu`, `alpha`. Must be supplied when `fit="vi"` or when MCMC updates for Theta are disabled.
#'     \item `W`: numeric matrix `n x q` (starting latent factors, required/used only for `method="latent"`).
#'     \item `Ddiag`: numeric vector of length `q` (diagonal noise variance, used only for `method="latent"`; defaults to `rep(1, q)`).
#'   }
#' @param opts Optional named list of algorithmic and model options:
#'   \itemize{
#'     \item `matern`: integer (0 = squared exponential where `nu` acts as the exponent; 1 = Matern where `nu` is smoothness). Defaults to 1.
#'     \item `nu`: numeric. Baseline smoothness parameter used for `"auto"` starting values. Defaults to 0.5.
#'     \item `num_threads`: integer. Number of OpenMP threads to use. Automatically defaults to available cores via `RhpcBLASctl`.
#'     \item `update_Theta`: integer vector of length 3 indicating which of (`phi`, `nu`, `alpha`) to update via MCMC (1 = update, 0 = fixed). Defaults to `c(0,0,0)` for latent, `c(1,0,1)` for response. \emph{Note: `alpha` is forced to 0 for `method="latent"`}. With `c(0,0,1)` (response MCMC) the alpha moves reuse factorisations of the fixed parent correlations, cached once per distinct (`phi`, `nu`), so no Vecchia factor is rebuilt; this holds with or without `n_clusters` (ignored here, since nothing is shared). The output then includes `alpha_counts` (proposals, acceptances per outcome). This needs distinct coordinates; otherwise the standard updates run.
#'     \item `tol`: numeric. Convergence tolerance for Variational Inference. Defaults to `1e-2`.
#'     \item `vi_pred_smp`: integer. Number of predictive samples to draw when using VI. Defaults to 0.
#'     \item `iwvi_iter`: integer. Number of IW-VI iterations when `fit = "iwvi"`. Defaults to 600.
#'     \item `iwvi_lr`, `iwvi_lr_df`: numeric. Adam step sizes for the IW-VI location and df/shape parameters. Defaults to 0.01 and 0.03.
#'     \item `cg_preconditioner`: character or integer. CG preconditioner for
#'       the latent CG-based fits — the MCMC joint BW block sampler
#'       (`debug$sampling = 1L`), the MCMC per-outcome sequential sampler
#'       (`debug$sampling = 3L`), and the latent VI fit (`fit = "vi"`, which
#'       always uses the joint block sampler). Choices:
#'       \itemize{
#'         \item `"auto"` (default): resolves to `"vadu"` for MCMC and to
#'           `"postcov"` for the latent VI fit.
#'         \item `"jacobi"`: diagonal of the joint precision operator. Cheap per
#'           apply; usually weak. Available only by explicit request.
#'         \item `"vadu"`: Vecchia-approximation-with-diagonal-update
#'           preconditioner (Kündig & Sigrist). Reuses the prior Vecchia factor
#'           and folds the likelihood diagonal into it, coupling outcomes exactly
#'           through Σ; no posterior factor is built per sweep. The default.
#'         \item `"postcov"`: a single block-Vecchia factor of the \emph{joint}
#'           posterior covariance with `q×q` blocks that couple all outcomes at a
#'           location through `R_i = Λ_i Σ Λ_i` shrunk by the local datum. Far fewer
#'           CG iterations than `"vadu"` on confounded / high-cross-correlation
#'           problems, at roughly 2× the per-iteration cost. Block latent sampler
#'           (`debug$sampling = 1L`) only; `debug$sampling = 3L` falls back to `"vadu"`.
#'       }
#'       Ignored for the single-site MCMC sampler (`debug$sampling = 2L`) and
#'       for `method = "response"`.
#'   }
#' @param debug Optional named list of MCMC controls, primarily for targeted development and sampling restriction:
#'   \itemize{
#'     \item `sampling`: integer. Specifies the latent-model sampler variant. Used only when `method="latent"` and `fit="mcmc"`. Options are `1L` for full block, `2L` for single-site sequential, `3L` for single-outcome sequential.
#'     \item `sample_Beta`: logical. Whether to sample regression coefficients (`Beta`). Defaults to `TRUE`.
#'     \item `sample_Sigma`: logical. Whether to sample `Sigma`. Defaults to `TRUE`.
#'     \item `sample_Ddiag`: logical. Whether to sample `Ddiag` in latent-model MCMC. Defaults to `TRUE`.
#'   }
#'
#' @return A comprehensively formatted list containing:
#' \itemize{
#'   \item \strong{Model Parameters}: Fitted matrices/arrays for `Theta`, `Beta`, `Sigma`. 
#'   \item \strong{VI posterior for Sigma}: If `fit="vi"` or `fit="iwvi"`, `Sigma_UQ` and `Sigma_df` give \eqn{q(\Sigma) = IW(}`Sigma_UQ`, `Sigma_df`\eqn{)}, with mean `Sigma = Sigma_UQ / (Sigma_df - q - 1)`. Draw from it with `apply(rWishart(N, Sigma_df, solve(Sigma_UQ)), 3, solve)`. `Sigma_df` is `n` for `method="response"` (Jeffreys prior), `n + q` for `method="latent", fit="vi"`, and the fitted df for `fit="iwvi"` (also in `iw$nu`).
#'   \item \strong{Latent States}: If `method="latent"`, includes `W` (reordered to match the original input `Y` coordinates) and `Ddiag`.
#'   \item \strong{Imputed Data}: If `method="response"`, `fit="mcmc"`, and `Y` contained `NA`s, returns `Y_missing_indices`, `Y_missing_col`, and `Y_missing_samples` mapped back to the original spatial ordering.
#'   \item \strong{Metadata}: `call`, `method`, `fit`, `gridded` (boolean indicating if a regular grid was detected), `dag_opts`, `dag_info`, and original `coords`.
#' }
#'
#' @examples
#' \dontrun{
#' # Example 1: Fit a GP-IOX response model using Variational Inference (VI)
#' fit_vi <- spiox(
#'   Y = Y, 
#'   X = X, 
#'   coords = coords, 
#'   m = 15, 
#'   method = "response", 
#'   fit = "vi", 
#'   iter = 200, 
#'   print_every = 100,
#'   opts = list(num_threads = 4)
#' )
#' 
#' # Example 2: Fit a GP-IOX latent model using MCMC (with automatic imputation if Y has NAs)
#' fit_mcmc <- spiox(
#'   Y = Y, 
#'   X = X, 
#'   coords = coords, 
#'   method = "latent", 
#'   fit = "mcmc", 
#'   iter = 1000, 
#'   starting = "auto"
#' )
#' }
#' @export
spiox <- function(Y, X, coords, m = 15, 
                  method = c("response", "latent"),
                  fit = c("mcmc", "vi", "iwvi"),
                  iter = 1000, print_every = 100, 
                  starting = "auto", opts = NULL, debug = NULL) {
  
  # ---------------------------------------------------------------------------
  # 1. Argument Matching & Data Validation
  # ---------------------------------------------------------------------------
  method <- match.arg(method)
  fit    <- match.arg(fit)
  if (fit == "iwvi" && method != "latent") stop("fit = 'iwvi' is only available for method = 'latent'.")
  
  Y <- as.matrix(Y)
  X <- as.matrix(X)
  coords <- as.matrix(coords)
  
  if( (fit == "vi") & (method == "response") ){
    cc <- complete.cases(Y)
    
    Y <- Y[cc,,drop=FALSE]
    X <- X[cc,,drop=FALSE]
    coords <- coords[cc,,drop=FALSE]
    
    nava <- sum(cc)
    message(paste0("Fitting on ", nava, " points (others are partly missing)"))
  }
  
  n <- nrow(Y)
  q <- ncol(Y)
  p <- ncol(X)
  d <- ncol(coords)
  
  stopifnot(
    "X must have same number of rows as Y" = nrow(X) == n, 
    "coords must have same number of rows as Y" = nrow(coords) == n, 
    "coords must be 2-dimensional" = d == 2L
  )
  
  # ---------------------------------------------------------------------------
  # 2. Spatial Grid Evaluation & Vecchia DAG Construction
  # ---------------------------------------------------------------------------
  # Helper to check if coordinates fall on a regular grid
  is_gridded <- function(xy, tol = sqrt(.Machine$double.eps)) {
    x <- sort(unique(xy[, 1]))
    y <- sort(unique(xy[, 2]))
    dx <- diff(x)
    dy <- diff(y)
    
    ok_step <- function(d) {
      length(d) <= 1L || 
        max(d, na.rm = TRUE) <= tol || 
        (max(d) - min(d) <= tol * max(1, max(d)))
    }
    
    nx <- length(x)
    ny <- length(y)

    # spacing first: scattered locations fail it, so unique() and nx * ny (which can exceed the integer
    # range, e.g. nx = ny = n > 46340) are only evaluated for candidate grids
    ok_step(dx) && ok_step(dy) && (nrow(unique(xy)) == as.numeric(nx) * ny)
  }
  
  gridded <- is_gridded(coords)
  dag <- dag_vecchia_o(coords, m, gridded)
  dag_opts <- if (gridded) -1L else 0L
  
  # ---------------------------------------------------------------------------
  # 3. Model & Debug Options Setup
  # ---------------------------------------------------------------------------
  # Set method-specific defaults for Theta updates
  default_update_theta <- if (method == "latent") c(0L, 0L, 0L) else c(1L, 0L, 1L)
  
  opts_defaults <- list(
    update_Theta      = default_update_theta,
    num_threads       = RhpcBLASctl::get_num_cores(),
    tol               = 1e-2,
    matern            = 1,
    nu                = 0.5,
    vi_pred_smp       = 0,
    iwvi_iter         = 600,
    iwvi_lr           = 0.01,
    iwvi_lr_df        = 0.03,
    # CG preconditioner choice for the latent MCMC samplers (sampling = 1 and 3).
    # One of: "auto", "jacobi", "vadu", "postcov".  "auto" (default) resolves to
    # "vadu".  Ignored for method = "response" and the single-site sampler (sampling = 2).
    cg_preconditioner = "auto",
    # Block latent sampler (debug$sampling = 1L) only: how B and W are drawn.
    #   TRUE  (default): joint (B, W) PCG sample (gibbs_BW_block); the B-W coupling is
    #                    preconditioned by a shared symmetric block Gauss-Seidel wrap.
    #   FALSE          : blocked route — B|W (conjugate), W|B (precision-domain PCG),
    #                    then an ASIS non-centred B refresh.  Forced FALSE for
    #                    sampling != 1 (no joint block) and method = "response".
    joint_BW = TRUE,
    # How often the Σ/Ddiag-dependent preconditioner factors are rebuilt during MCMC.
    # A preconditioner only speeds up CG and never shifts the target, so any cadence
    # is valid; tracking the live Σ/Ddiag ("always") empirically beats freezing.
    #   "always" (default): rebuild every sweep from the live Σ/Ddiag.
    #   "auto"            : per-PC — "always" for postcov (cheap rebuild),
    #                       "once" otherwise.
    #   "once"            : build once at the autostart values, then freeze (exact).
    # NOTE: "vadu" always rebuilds regardless (its factor is a trivially cheap
    # dscale recompute).
    cg_rebuild = "always",
    cg_energy_tol = 0.15,
    # MCMC only (latent and response). n_clusters = J < q: outcomes form J clusters sharing theta (one Vecchia
    # factor per cluster); labels and theta_c are sampled. NULL (or q) keeps one theta per outcome.
    # Response model with alpha sampled (update_Theta[3] = 1): alpha stays per outcome and only phi (and nu) are
    # shared; needs distinct coordinates. Output then includes cluster_alpha_counts. If alpha is the only sampled
    # element there is nothing to share and n_clusters is ignored (see update_Theta = c(0,0,1)).
    n_clusters = NULL,
    cluster_start = NULL,   # optional initial labels in 1..n_clusters (default: k-means on the starting theta)
    cluster_e0 = 1          # cluster weights ~ Dirichlet(cluster_e0 / n_clusters)
  )
  opts <- modifyList(opts_defaults, if (is.null(opts)) list() else opts)
  if (!is.null(opts$n_clusters) && opts$n_clusters < q && fit != "mcmc")
    stop("opts$n_clusters < q is only available for fit = 'mcmc'.")
  opts$vi_pred_smp <- as.integer(opts$vi_pred_smp)
  opts$iwvi_iter <- as.integer(opts$iwvi_iter)
  if (fit == "iwvi" && opts$iwvi_iter < 1L) stop("opts$iwvi_iter must be >= 1 for fit = 'iwvi'.")
  stopifnot("opts$update_Theta must be length 3" = length(opts$update_Theta) == 3L)

  # Translate opts$cg_preconditioner from string to integer code expected by
  # the C++ side.  Codes (sampling = 1 block sampler and sampling = 3 per-outcome
  # sequential sampler both honour all of these):
  #   0 = auto       (resolves to vadu)
  #   1 = jacobi     (diagonal of the precision operator; manual only)
  #   2 = vadu       (Vecchia-approx-with-diagonal-update PC; Kündig & Sigrist)
  #   3 = postcov (multivariate — one block-Vecchia factor of the JOINT posterior
  #                   covariance, q×q blocks coupling all outcomes per location.
  #                   sampling=1 only; sampling=3 falls back to vadu.)
  cg_pc_codes <- c(auto = 0L, jacobi = 1L, vadu = 2L, postcov = 3L)
  cg_pc_key <- if (is.numeric(opts$cg_preconditioner)) {
    as.integer(opts$cg_preconditioner)
  } else {
    code <- cg_pc_codes[tolower(as.character(opts$cg_preconditioner))]
    if (is.na(code)) {
      stop("Invalid opts$cg_preconditioner: '",
           opts$cg_preconditioner,
           "'. Use one of: ", paste(names(cg_pc_codes), collapse = ", "), ".")
    }
    code
  }
  opts$cg_preconditioner_int <- cg_pc_key

  # Translate opts$cg_rebuild (preconditioner rebuild cadence) to integer:
  #   0 = auto (always for vadu/postcov), 1 = always, 2 = once.
  cg_rebuild_codes <- c(auto = 0L, always = 1L, once = 2L)
  opts$cg_rebuild_int <- if (is.numeric(opts$cg_rebuild)) {
    as.integer(opts$cg_rebuild)
  } else {
    code <- cg_rebuild_codes[tolower(as.character(opts$cg_rebuild))]
    if (is.na(code)) {
      stop("Invalid opts$cg_rebuild: '", opts$cg_rebuild,
           "'. Use one of: ", paste(names(cg_rebuild_codes), collapse = ", "), ".")
    }
    code
  }



  # Thread management
  if (opts$num_threads > 1) {
    RhpcBLASctl::blas_set_num_threads(1)
    message(paste0("BLAS threads set to 1, OMP threads set to ", opts$num_threads))
  } else {
    message("OMP threads set to 1.")
  }
  
  # Debug controls (primarily for MCMC development)
  debug_defaults <- list(
    sampling     = 1L,  # 1 = full block
    sample_Beta  = TRUE,
    sample_Sigma = TRUE,
    sample_Ddiag = TRUE
  )
  debug <- modifyList(debug_defaults, if (is.null(debug)) list() else debug)

  # joint_BW only applies to the block sampler (sampling=1); the single-site (2) and
  # per-outcome sequential (3) samplers have no joint (B, W) block, so force it FALSE
  # there rather than erroring on the joint_BW = TRUE default.
  if (method == "latent" && as.integer(debug$sampling) != 1L) {
    opts$joint_BW <- FALSE
  }

  # ---------------------------------------------------------------------------
  # 4. Starting Values Initialization
  # ---------------------------------------------------------------------------
  auto_do <- is.character(starting) && length(starting) == 1 && starting == "auto"

  if (!auto_do && !is.list(starting)) {
    stop("Invalid input for 'starting'. Specify 'auto' or provide a list.")
  }

  # Decide whether the starting values can be trusted as (untouched) autostart
  # output.  TRUE for starting = "auto" or for an autostart() list left unchanged;
  # FALSE for a user-built list or an autostart() list with any edited element.
  # autostart() stamps a reference copy in attr(., "spiox_autostart_ref"); we
  # recompute identity against it (see autostart()).
  starting_edited <- FALSE       # autostart list that the user modified
  starting_user   <- FALSE       # list not produced by autostart at all
  if (auto_do) {
    starting_is_autostart <- TRUE
  } else {
    ref <- attr(starting, "spiox_autostart_ref")
    if (is.null(ref)) {
      starting_is_autostart <- FALSE
      starting_user <- TRUE
    } else {
      cur <- starting
      attr(cur, "spiox_autostart_ref") <- NULL
      starting_is_autostart <- identical(cur, ref)
      starting_edited <- !starting_is_autostart
    }
  }

  if (auto_do) {
    # Generate automatic starting values
    starting <- autostart(Y, X, coords, method, m = m, opts$nu)
    Beta_start  <- starting$Beta
    Sigma_start <- starting$Sigma
    Theta       <- starting$Theta
    
    if (method == "latent") {
      W_start     <- starting$W
      Ddiag_start <- starting$Ddiag
    }
  } else {
    # Process user-provided starting values
    `%||%` <- function(a, b) if (!is.null(a)) a else b
    
    # Common variables
    Beta_start  <- starting$Beta  %||% matrix(0, nrow = p, ncol = q)
    Sigma_start <- starting$Sigma %||% diag(q)
    
    # Latent-only variables
    if (method == "latent") {
      W_start     <- starting$W     %||% matrix(0, nrow = n, ncol = q)
      Ddiag_start <- starting$Ddiag %||% diag(q)
    } 
    
    # Validate Theta based on user's fit/update options
    if (all(opts$update_Theta == 0L) && is.null(starting$Theta)) {
      stop("starting$Theta must be supplied when update_Theta = c(0,0,0).")
    }
    if (fit %in% c("vi", "iwvi") && is.null(starting$Theta)) {
      stop("starting$Theta (3 x q with rows phi, nu, alpha) must be supplied for fit='vi' or 'iwvi'.")
    }
    
    Theta <- starting$Theta %||% NULL
    
    if (!is.null(Theta)) {
      Theta <- as.matrix(Theta)
      stopifnot("Theta must be 3 x q" = nrow(Theta) == 3L, ncol(Theta) == q)
    } else {
      # Fallback defaults if Theta is partially updated
      alpha_default <- ifelse(method == "latent", 0, 0.1)
      Theta <- rbind(10, 0.5, alpha_default)
    }
    rownames(Theta) <- c("phi", "nu", "alpha")
    
    # Alert user if they passed invalid alpha for latent method
    if (method == "latent" && !is.null(Theta)) {
      alpha <- as.numeric(Theta[3, ])
      if (any(abs(alpha) > 0)) {
        warning("In method='latent', alpha (last row of starting$Theta) should be 0; nonzero values were supplied.")
      }
    }
  }
  
  # Construct the full Theta start matrix (adding placeholder sigmasq)
  Theta_start <- rbind(
    phi     = Theta[1, , drop = FALSE],
    sigmasq = rep(1, q),                 # Internal tracking, discarded later
    nu      = Theta[2, , drop = FALSE],
    alpha   = Theta[3, , drop = FALSE]
  )
  
  # Format the update bools (phi, sigmasq (fixed 0), nu, alpha)
  update_Theta_full <- as.integer(
    c(opts$update_Theta[1], 0L, opts$update_Theta[2], opts$update_Theta[3])
  )
  if(method == "latent"){
    if(opts$update_Theta[3] == 1){
      update_Theta_full[4] <- 0
      warning("MCMC for alpha disabled because method = 'latent' (opts$update_Theta[3] forced to 0)")
    }
  }
  
  # Warn when the starting values cannot be trusted as untouched autostart output
  # for the latent MCMC sampler: the CG preconditioner is built (at least
  # initially, and entirely under the default cg_rebuild = "once") from those
  # values, so a poor start degrades CG efficiency.
  if (!starting_is_autostart && method == "latent" && fit == "mcmc") {
    src_msg <- if (starting_edited) {
      "Starting values came from autostart() but at least one element was edited"
    } else {
      "Starting values were user-provided"
    }
    warning(src_msg, " (autostart_used = FALSE). The CG preconditioner is built ",
            "from these starting values (only once under the default ",
            "cg_rebuild = 'once'); a poor start can slow CG. Passing ",
            "starting = 'auto' (or unmodified autostart() output) is a safer option.")
  }

  # ---------------------------------------------------------------------------
  # 5. Model Dispatch
  # ---------------------------------------------------------------------------
  out <- switch(
    paste(method, fit, sep = ":"),
    
    "response:mcmc" = spiox_response(
      Y[dag$order,,drop=F], X[dag$order,,drop=F], coords[dag$order,,drop=F], 
      dag$dag,
      Beta_start, Sigma_start, Theta_start,
      mcmc         = iter, 
      print_every  = print_every, 
      matern       = opts$matern, 
      dag_opts     = dag_opts,
      sample_Beta  = debug$sample_Beta, 
      sample_Sigma = debug$sample_Sigma,
      update_Theta = update_Theta_full,
      num_threads  = as.integer(opts$num_threads),
      n_clusters   = as.integer(if (is.null(opts$n_clusters)) 0L else opts$n_clusters),
      cluster_start = if (is.null(opts$cluster_start)) NULL else as.integer(opts$cluster_start),
      cluster_e0   = as.numeric(opts$cluster_e0)
    ),
    
    "latent:mcmc" = spiox_latent(
      Y[dag$order,,drop=F], X[dag$order,,drop=F], coords[dag$order,,drop=F],
      dag$dag,
      Beta_start,
      W_start[dag$order,,drop=F],
      Sigma_start, Theta_start, Ddiag_start,
      mcmc              = iter,
      print_every       = print_every,
      matern            = opts$matern,
      dag_opts          = dag_opts,
      sample_Beta       = debug$sample_Beta,
      sample_Sigma      = debug$sample_Sigma,
      sample_Ddiag      = debug$sample_Ddiag,
      update_Theta      = update_Theta_full,
      num_threads       = as.integer(opts$num_threads),
      sampling          = as.integer(debug$sampling),
      cg_preconditioner = opts$cg_preconditioner_int,
      joint_BW          = isTRUE(opts$joint_BW),
      cg_rebuild        = opts$cg_rebuild_int,
      cg_energy_tol     = as.numeric(opts$cg_energy_tol),
      n_clusters        = as.integer(if (is.null(opts$n_clusters)) 0L else opts$n_clusters),
      cluster_start     = if (is.null(opts$cluster_start)) NULL else as.integer(opts$cluster_start),
      cluster_e0        = as.numeric(opts$cluster_e0)
    ),

    "response:vi" = spiox_response_vi(
      Y[dag$order,,drop=F], X[dag$order,,drop=F], coords[dag$order,,drop=F],  
      dag$dag, dag_opts,
      Theta        = Theta_start, 
      Sigma_start  = Sigma_start, 
      Beta_start   = Beta_start,
      print_every  = print_every, 
      matern       = opts$matern,
      num_threads  = as.integer(opts$num_threads)
    ),
    
    "latent:vi" = ,
    "latent:iwvi" = spiox_latent_vi(
      Y[dag$order,,drop=F], X[dag$order,,drop=F], coords[dag$order,,drop=F], 
      dag$dag, dag_opts,
      Theta        = Theta_start, 
      Sigma_start  = Sigma_start, 
      Beta_start   = Beta_start,
      W_start      = W_start[dag$order,,drop=F],
      Ddiag_start  = Ddiag_start,
      matern       = opts$matern,
      num_threads  = as.integer(opts$num_threads),
      print_every  = print_every,
      tol          = opts$tol,
      max_iter     = iter,
      vi_pred_smp = opts$vi_pred_smp,
      cg_preconditioner = opts$cg_preconditioner_int,
      iw_iter      = if (fit == "iwvi") opts$iwvi_iter else 0L,
      iw_lr        = opts$iwvi_lr,
      iw_lr_df     = opts$iwvi_lr_df
    ),
    
    stop("Unknown method/fit combination.")
  )

  # The single-site sampler (sampling = 2) has no CG solve, so any explicit
  # cg_preconditioner choice is accepted but ignored.  Let the user know.
  if (method == "latent" && fit == "mcmc" &&
      as.integer(debug$sampling) == 2L && opts$cg_preconditioner_int > 0L) {
    message("Note: cg_preconditioner is ignored for debug$sampling = 2L ",
            "(single-site Gibbs has no CG solve).")
  }

  # ---------------------------------------------------------------------------
  # 6. Format and Return Output
  # ---------------------------------------------------------------------------
  # Remove the internal 'sigmasq' placeholder from Theta for consistency
  if ("Theta" %in% names(out)) {
    out$Theta <- out$Theta[-2, , , drop = FALSE]
  } else {
    out$Theta <- Theta_start[-2, , drop = FALSE]
  }
  
  # reorder W
  if ("W" %in% names(out)) {
    if(fit == "mcmc"){
      # an array with samples in the third dimension
      out$W <- out$W[order(dag$order),,,drop=FALSE]  
    } else {
      # not an array
      out$W <- out$W[order(dag$order),,drop=FALSE]
    }
  } 
  
  # indices of imputed, response:mcmc
  if ( any(is.na(Y)) && 
       ((method == "response" && fit == "mcmc") || 
        (method == "latent" && fit != "mcmc")) ) {
    ord <- dag$order
    cur <- which(is.na(Y[ord, ]))
    tgt <- as.numeric(which(is.na(Y)))
    
    # map current indices to original-space indices
    n <- nrow(Y)
    row_reord <- ((cur - 1) %% n) + 1
    col_idx   <- ((cur - 1) %/% n) + 1
    row_orig  <- ord[row_reord]
    orig_idx  <- row_orig + (col_idx - 1) * n
    
    # orig_idx is a permutation of tgt; find the reordering
    reorder <- match(tgt, orig_idx)
    
    out$Y_missing_indices <- tgt
    out$Y_missing_samples <- out$Y_missing_samples[reorder, , drop=FALSE]
    out$Y_missing_col <- ((tgt - 1) %/% n) + 1
  }
  
  # Append metadata to the output object
  out$call     <- match.call()
  out$method   <- method
  out$fit      <- fit
  # TRUE when the run used trustworthy autostart values: starting = "auto" or an
  # unmodified autostart() list.  FALSE for a user-built list or an autostart()
  # list with any edited element.
  out$autostart_used <- isTRUE(starting_is_autostart)
  out$gridded  <- gridded
  out$dag_opts <- dag_opts
  out$dag_info <- dag
  out$coords   <- coords
  
  return(out)
}