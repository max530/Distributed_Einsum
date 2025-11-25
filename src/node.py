class Node:

    def __init__(self, tensor_string, dimension_sizes, tensor, data_type):
        self.dimension_sizes = dimension_sizes
        self.strides = {}
        
        self.num_dimensions = len(tensor_string)
        self.tensor_string = tensor_string
        self.tensor_string_orig = tensor_string

        # true for all input tensors that need to be permuted before contraction
        self.permute = False
        self.permute_map = []

        self.tensor = tensor

        self.shape = []
        self.data_type = data_type

        # offset vectors for m and n dimensions
        self.offset_vec = []



    def init_strides(self):
        stride = 1
        for i in range( len(self.tensor_string) - 1, -1 , -1):
            ch = self.tensor_string[i]
            size = self.dimension_sizes[ch]

            self.strides[ch] = stride
            stride *= size

    def generate_permute_map(self):
        for ch in self.tensor_string:
            index_orig = self.tensor_string_orig.find(ch)
            self.permute_map.append(index_orig)
        
        if self.permute_map == list(range( 0, self.num_dimensions )):
            self.permute = False


    def generate_shape(self):
        for ch in self.tensor_string:
            self.shape.append(self.dimension_sizes[ch])

    
    def generate_offset_vector(self, mn_dims, total_m_size):
        current_sizes = [0 for i in range(len(mn_dims))]
        current_offset = 0

        for i in range(total_m_size):
            self.offset_vec.append(current_offset)

            for j in range(len(mn_dims) - 1, -1, -1):
                ch = mn_dims[j]
                current_sizes[j] += 1
                current_offset += self.strides[ch]

                if current_sizes[j] < self.dimension_sizes[ch]:
                    break

                current_sizes[j] = 0
                current_offset -= self.dimension_sizes[ch] * self.strides[ch]
        






    
    def print_node(self):
        print("node", self.tensor_string, ":")
        print("   strides:", self.strides)
        print("   permute map:", self.permute_map)

