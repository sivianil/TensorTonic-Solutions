import numpy as np 
def tile_order(M: int, N: int, BLOCK_M: int, BLOCK_N: int, GROUP_M: int) -> list:
    """
    Returns [tile_row, tile_col] for every program id, in program id order.
    """
    res = []
    m_tiles = np.ceil(M/BLOCK_M).astype(int)
    n_tiles = np.ceil(N/BLOCK_N).astype(int)
    num_programs = m_tiles * n_tiles 
    # program id range from 0 to num_programs - 1
    for pid in range(0, num_programs):
        num_pid_in_group = GROUP_M * n_tiles
        # Find the id of the group the program located in
        group_id = pid // num_pid_in_group
        # Get row id of the first program in the group (base)
        first_pid_m = group_id * GROUP_M
        # Find the group size. If the m_tiles not divisible by GROUP_M, last group becomes smaller
        group_size_m = min(m_tiles - first_pid_m, GROUP_M)

        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        res.append([pid_m, pid_n])

    return res
        
