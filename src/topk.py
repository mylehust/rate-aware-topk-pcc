import numpy as np
import loss_functions

# Return the top-k indices of a block
def largest_indices(blk, k):
    """Returns the n largest indices from a numpy array."""
    k = int(k)

    if k < 1:
        k = 1

    flat = blk.flatten()
    indices = np.argpartition(flat, -k)[-k:]
    indices = indices[np.argsort(-flat[indices])]
    indices3d = np.unravel_index(indices, blk.shape)

    return np.array(indices3d).transpose()


def full_topk_optimization(ori_geo, ori_norm, rec_geo, num_points, topk_metric, blk_size, max_rho=10, patience=5):
    
    geo_metric = loss_functions.get_metrics(topk_metric)

    best_psnr = 0
    counter = 0
    best_rho = 0

    for k in np.arange(0.1, max_rho + 0.1, 0.1):

        tmp_idx = rec_geo[:round(num_points*k)]
        tmp_psnr = loss_functions.psnr(geo_metric(ori_geo, tmp_idx, ori_norm)[0], blk_size - 1)

        if tmp_psnr > best_psnr:
            best_psnr = tmp_psnr
            best_rho = k
            counter = 0
        else:
            counter = counter + 1
            if counter == patience:
                break

    return best_rho

def adaptive_fast_topk_optimization(
    ori_geo,
    ori_norm,
    rec_geo,
    num_points,
    geo_metric,
    blk_size,
    base_psnr_thresh=0.025,
    base_multiplying_factor=2,
    initial_rho=1,
    max_rho=10,
):
    """Fast Top-K search with parameters linearly adapted by block occupancy."""
    if num_points <= 0:
        return 1.0
    if len(rec_geo) == 0:
        return 1.0

    min_rho = 1.0 / num_points
    rec_limit_rho = max(min_rho, len(rec_geo) / num_points)
    adaptive_max_rho = min(max_rho, rec_limit_rho)

    # Linearly adapt the search parameters from the input block size.
    # With the default values, the interpolation anchors are:
    #   500 points  -> psnr_thresh=0.025, factor=2
    #   2000 points -> psnr_thresh=0.05,  factor=3
    #   6000 points -> psnr_thresh=0.1,   factor=4
    point_anchors = np.asarray([500, 2000, 6000], dtype=np.float64)
    psnr_thresh_anchors = np.asarray([
        base_psnr_thresh,
        base_psnr_thresh * 2,
        base_psnr_thresh * 4,
    ], dtype=np.float64)
    factor_anchors = np.asarray([
        base_multiplying_factor,
        base_multiplying_factor + 1,
        base_multiplying_factor + 2,
    ], dtype=np.float64)

    psnr_thresh = float(np.interp(num_points, point_anchors, psnr_thresh_anchors))
    adaptive_factor = float(np.interp(num_points, point_anchors, factor_anchors))
    adaptive_factor = max(1.1, adaptive_factor)

    return fast_topk_optimization(
        ori_geo,
        ori_norm,
        rec_geo,
        num_points,
        geo_metric,
        blk_size,
        psnr_thresh=psnr_thresh,
        multiplying_factor=adaptive_factor,
        initial_rho=initial_rho,
        max_rho=adaptive_max_rho,
    )
    
def fast_topk_optimization(ori_geo: np.ndarray, 
                             ori_norm: np.ndarray, 
                             rec_geo: np.ndarray, 
                             num_points: int, 
                             geo_metric: str, 
                             blk_size: int, 
                             psnr_thresh: float = 0.025, 
                             multiplying_factor: float = 2,
                             initial_rho: float = 1, 
                             max_rho: float = 10
                             ):
    """ Finds the rho value that maximizes a given metric using fast search"""
    geo_metric = loss_functions.get_metrics(geo_metric)
    
    # Sets initial value for rho
    rho = initial_rho

    # Declares variables to hold the known lower and upper limit for the optimal rho
    upper_limit_rho = None
    lower_limit_rho = None
      
    # Obtains block with number of points defined by rho
    rho_num_points = round(num_points*rho)
    tmp_idx = rec_geo[:rho_num_points]

    # Computes geometric metric setting each block as the reference
    mse_sym, mse_AB, mse_BA = geo_metric(ori_geo, tmp_idx, ori_norm)
    psnr_AB = loss_functions.psnr(mse_AB, blk_size - 1)
    psnr_BA = loss_functions.psnr(mse_BA, blk_size - 1)
    psnr_diff = psnr_AB - psnr_BA
    psnr_sym = min(psnr_AB, psnr_BA)

    # Creates list that stores all evaluated values for rho and corresponding obtained metric value
    tested_rho_num_points = [rho_num_points]
    tested_rho_psnr = [psnr_sym]
    
    # If the PSNR difference is close to zero, then the tested rho is optimal
    # Otherwise, keep iterating until the difference is under the threshold
    while abs(psnr_diff) > psnr_thresh:

        # If psnr_BA > psnr_AB, the evaluated rho is under the optimal value.
        # lower_limit_rho can be set to the current rho
        if psnr_diff < 0:
            lower_limit_rho = rho
            if upper_limit_rho is None:

                if rho == max_rho:
                    break

                # If no upper_limit_rho has been found, keep multiplying rho by a fixed factor
                rho *= multiplying_factor
                rho = min(rho, max_rho)
            else:
                # Otherwise, set rho to the middle point between lower and upper limit
                rho = (lower_limit_rho + upper_limit_rho) / 2
        # If psnr_AB > psnr_BA, the evaluated rho is above the optimal value.
        # upper_limit_rho can be set to the current rho
        else:
            upper_limit_rho = rho
            if lower_limit_rho is None:
                # If no lower_limit_rho has been found, keep dividing rho by a fixed factor
                rho /= multiplying_factor
            else:
                # Otherwise, set rho to the middle point between lower and upper limit
                rho = (lower_limit_rho + upper_limit_rho) / 2

        # Obtains block with number of points defined by rho
        rho_num_points = round(num_points*rho)
        tmp_idx = rec_geo[:rho_num_points]

        # If this number of points has already been trying, stop process
        if rho_num_points in tested_rho_num_points:
            break

        # Computes geometric metric setting each block as the reference
        mse_sym, mse_AB, mse_BA = geo_metric(ori_geo, tmp_idx, ori_norm)
        psnr_AB = loss_functions.psnr(mse_AB, blk_size - 1)
        psnr_BA = loss_functions.psnr(mse_BA, blk_size - 1)
        psnr_diff = psnr_AB - psnr_BA
        psnr_sym = min(psnr_AB, psnr_BA)

        # Appends evaluated values for rho and corresponding obtained metric value to list
        tested_rho_num_points.append(rho_num_points)
        tested_rho_psnr.append(psnr_sym)

    # The final rho is defined as the value giving the best symmetric PSNR across all tested values
    best_rho_index = np.argmax(np.asarray(tested_rho_psnr))
    best_rho = tested_rho_num_points[best_rho_index] / num_points
    
    return best_rho
