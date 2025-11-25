from sympy import divisors

# class to find a distribution strategy for a given binary contraction and number of devices

class DistributionStrategy:
    def __init__(self, num_devices, b_dims, m_dims, n_dims, k_dims, size_M, size_N, size_K, stride_one_dim_left, stride_one_dim_right, dimension_sizes):
        # m, n, k dims include stride 1 dimensions
        self.b_dims = b_dims
        self.m_dims = m_dims
        self.n_dims = n_dims
        self.k_dims = k_dims
        self.size_M = size_M
        self.size_N = size_N
        self.size_K = size_K
        self.num_devices = num_devices
        self.stride_one_dim_left = stride_one_dim_left
        self.stride_one_dim_right = stride_one_dim_right
        self.dimension_sizes = dimension_sizes


        # outputs
        self.grid_shape_m = 1
        self.grid_shape_n = 1

        self.split_factor_M = 1
        self.split_factor_N = 1
        self.split_factor_K = 1

        self.split_dimension_M = ''
        self.split_dimension_N = ''
        self.split_dimension_K = ''

        self.num_panels_per_device = 1

        self.get_possible_meshes()
        self.define_device_mesh()

        self.split_factor_M = self.grid_shape_m
        self.split_factor_N = self.grid_shape_n

        self.find_split_dimensions()
        self.find_split_factor_K()

        if self.split_factor_K % self.grid_shape_n != 0:
            self.num_panels_per_device_left = self.split_factor_K // self.grid_shape_n + 1
        else:
            self.num_panels_per_device_left = self.split_factor_K // self.grid_shape_n
        
        if self.split_factor_K % self.grid_shape_m != 0:
            self.num_panels_per_device_right = self.split_factor_K // self.grid_shape_m + 1
        else:
            self.num_panels_per_device_right = self.split_factor_K // self.grid_shape_m

    def get_possible_meshes(self):
        # find all possible (grid_shape_m, grid_shape_n) such that grid_shape_m * grid_shape_n == num_devices
        if self.num_devices == 1:
            self.possible_meshes = [(1, 1)]
            return
        elif self.num_devices == 2:
            self.possible_meshes = [(1, 2), (2, 1)]
            return
        elif self.num_devices == 4:
            self.possible_meshes = [(1, 4), (2, 2), (4, 1)]
            return
        elif self.num_devices == 8:
            self.possible_meshes = [(1, 8), (2, 4), (4, 2), (8, 1)]
            return
        elif self.num_devices == 12:
            self.possible_meshes = [(1, 12), (2, 6), (3, 4), (4, 3), (6, 2), (12, 1)]
            return
        elif self.num_devices == 16:
            self.possible_meshes = [(1, 16), (2, 8), (4, 4), (8, 2), (16, 1)]
            return


    def define_device_mesh(self):
        # find a device mesh of shape (grid_shape_m, grid_shape_n), so that (size_M / grid_shape_m) and (size_N / grid_shape_n) are near each other
        best_diff = float('inf')
        best_mesh = (1, 1)

        for mesh in self.possible_meshes:
            grid_shape_m, grid_shape_n = mesh
            size_M_per_device = self.size_M / grid_shape_m
            size_N_per_device = self.size_N / grid_shape_n
            
            diff = abs(size_M_per_device - size_N_per_device)
            if diff < best_diff:
                best_diff = diff
                best_mesh = mesh
                self.grid_shape_m = grid_shape_m
                self.grid_shape_n = grid_shape_n


    def find_split_factor_K(self, strategy_type='balanced', memory_per_device=None, bytes_per_element=4):
        # find a split factor for K dimension
        # strategy balanced: try to find a K split such that size_K / split_factor_K is near size_M / grid_shape_m and size_N / grid_shape_n: square difference minimization
        # we only try split factors that are divisors of the k dimension sizes
        # strategy min: try to find the smallest possible split factor for K so that matrices can fit in memory

        self.split_factor_K = 1
        return


        if strategy_type == 'balanced':
            best_diff = float('inf')
            best_split_factor_K = 1

            possible_split_factors_K = set()
            for k_dim in self.k_dims:
                dim_size = self.dimension_sizes[k_dim]
                divs = divisors(dim_size)
                for d in divs:
                    possible_split_factors_K.add(d)
            
            for split_factor_K in sorted(possible_split_factors_K):
                size_K_per_device = self.size_K / split_factor_K
                size_M_per_device = self.size_M / self.grid_shape_m
                size_N_per_device = self.size_N / self.grid_shape_n

                diff = (size_K_per_device - size_M_per_device) ** 2 + (size_K_per_device - size_N_per_device) ** 2
                if diff < best_diff:
                    best_diff = diff
                    best_split_factor_K = split_factor_K
            
            self.split_factor_K = best_split_factor_K


        elif strategy_type == 'min':
            raise NotImplementedError("Min strategy for K split factor not implemented yet.")
                




    def find_split_dimensions(self):
        # find split dimensions
        # first we try to find an M dimension that is not the stride one dimension in the left operand
        # and that is divisible by the split factor for M
        # we choose the smallest such dimension
        # if not possible, we try the stride one dimension, if it's an M dimension

        minimum_dim_size = float('inf')

        for m_dim in self.m_dims:
            dim_size = self.dimension_sizes[m_dim]
            if dim_size >= self.split_factor_M and dim_size % self.split_factor_M == 0:
                if m_dim != self.stride_one_dim_left:
                    if dim_size < minimum_dim_size:
                        minimum_dim_size = dim_size
                        self.split_dimension_M = m_dim
        
        # if no split dimension found yet, try stride one dimension
        if self.split_dimension_M == '':
            if self.stride_one_dim_left in self.m_dims:
                dim_size = self.dimension_sizes[self.stride_one_dim_left]
                if dim_size >= self.split_factor_M and dim_size % self.split_factor_M == 0:
                    self.split_dimension_M = self.stride_one_dim_left
        
        if self.split_dimension_M == '':
            raise ValueError("No valid split dimension found for M")
        

        # now do the same for N dimension
        minimum_dim_size = float('inf')
        for n_dim in self.n_dims:
            dim_size = self.dimension_sizes[n_dim]
            if dim_size >= self.split_factor_N and dim_size % self.split_factor_N == 0:
                if n_dim != self.stride_one_dim_right:
                    if dim_size < minimum_dim_size:
                        minimum_dim_size = dim_size
                        self.split_dimension_N = n_dim

        # if no split dimension found yet, try stride one dimension
        if self.split_dimension_N == '':
            if self.stride_one_dim_right in self.n_dims:
                dim_size = self.dimension_sizes[self.stride_one_dim_right]
                if dim_size >= self.split_factor_N and dim_size % self.split_factor_N == 0:
                    self.split_dimension_N = self.stride_one_dim_right
        
        if self.split_dimension_N == '':
            raise ValueError("No valid split dimension found for N")

        
        # now find split dimension for K, check if it's not the stride one dimension in either operand
        minimum_dim_size = float('inf')
        for k_dim in self.k_dims:
            dim_size = self.dimension_sizes[k_dim]
            if dim_size >= self.split_factor_K and dim_size % self.split_factor_K == 0:
                if k_dim != self.stride_one_dim_left and k_dim != self.stride_one_dim_right:
                    if dim_size < minimum_dim_size:
                        minimum_dim_size = dim_size
                        self.split_dimension_K = k_dim
        
        # if no split dimension found yet, try stride one dimensions
        if self.split_dimension_K == '':
            if self.stride_one_dim_left in self.k_dims:
                dim_size = self.dimension_sizes[self.stride_one_dim_left]
                if dim_size >= self.split_factor_K and dim_size % self.split_factor_K == 0:
                    self.split_dimension_K = self.stride_one_dim_left
            
            elif self.stride_one_dim_right in self.k_dims:
                dim_size = self.dimension_sizes[self.stride_one_dim_right]
                if dim_size >= self.split_factor_K and dim_size % self.split_factor_K == 0:
                    self.split_dimension_K = self.stride_one_dim_right
            
        if self.split_dimension_K == '':
            raise ValueError("No valid split dimension found for K")
            
        