import numpy as np
def tile_order(M: int, N: int, BLOCK_M: int, BLOCK_N: int, GROUP_M: int) -> list:
    """
    Returns [tile_row, tile_col] for every program id, in program id order.
    """
    res = []
    tiles_m = np.ceil(M/BLOCK_M).astype(int)
    tiles_n = np.ceil(N/BLOCK_N).astype(int)
    # Total no of programs to run (each program calls for one tile)
    num_tiles = tiles_m * tiles_n

    for pid in range(num_tiles):
        # No of programs in group
        num_pid_in_group = GROUP_M * tiles_n
        # Find the ID of the group the program we're working on
        group_id = pid // num_pid_in_group
        # Get the row id of the first program in the group
        first_pid_m = group_id * GROUP_M
        # If the tiles_m is not divisible by GROUP_M, last group is smaller
        group_size_m = min(tiles_m - first_pid_m, GROUP_M)

        # Row id of the program in launch grid
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        res.append([pid_m, pid_n])

    return res 
    
