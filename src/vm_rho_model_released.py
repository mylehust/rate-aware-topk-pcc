"""Use the existing CLI with the per-block GPU-release encoder variant."""
import sys
import geo_coding_rho_model_released

# Keep the original entry point and decoder unchanged. Spawned encoder workers
# resolve the function through geo_coding_rho_model_released's own module name.
sys.modules['geo_coding_rho_model'] = geo_coding_rho_model_released
from vm_rho_model import main

if __name__ == '__main__':
    main()
