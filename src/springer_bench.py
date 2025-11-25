from bench import Benchmark
import torch
import os

class SpringerBench:
    def __init__(self):
        self.lines = []
        self.einsum_strings = []
        self.einsum_strings_full = []
        self.dim_sizes_dict = []

        self.read_file()
        self.fill_einsum_and_sizes()

        # read environment variable 'SPRINGER_ID' and parse it as an integer
        springer_id = os.getenv('SPRINGER_ID')
        if springer_id is not None:
            springer_id = int(springer_id)
            self.bench_single(springer_id, 'random_float', torch.float32)
        else:
            print('SPRINGER_ID environment variable not set, running all contractions.')
            self.bench_all('random_float', torch.float32)
        #self.bench_single(16, 'random_float', torch.float32)
        


    def read_file(self):
        with open('../springer_strings.txt', 'r') as file:
            data = file.read()
            
            self.lines = data.split('\n')
            self.lines.remove('')


    def sizes_to_dict(self, einsum, dim_sizes):
        einsum = einsum.replace(',', '')
        einsum = einsum.replace('->', '')
        einsum_sorted = sorted(set(list(einsum)))

        dim_sizes_dict_single = {}

        for i, ch in enumerate(einsum_sorted):
            dim_sizes_dict_single[ch] = dim_sizes[i]

        return dim_sizes_dict_single


    def fill_einsum_and_sizes(self):

        for line in self.lines:
            line = line.replace('\"', '')
            lines_split = line.split(' ')

            einsum_string_single = lines_split[0]
            einsum_single = []
            split_arrow = einsum_string_single.split('->')
            einsum_single.append(split_arrow[0].split(','))
            einsum_single.append(split_arrow[1])
            self.einsum_strings.append(einsum_single)
            self.einsum_strings_full.append(lines_split[0])

            dim_values_string = lines_split[1].split(',')

            dim_sizes_single = []
            for dim_size_string in dim_values_string:
                dim_sizes_single.append(int(dim_size_string))
            
            dim_sizes_dict_append = self.sizes_to_dict(lines_split[0], dim_sizes_single)
            self.dim_sizes_dict.append(dim_sizes_dict_append)



    def bench_all(self, tensor_values_type, data_type):
        self.bench_range(0, len(self.einsum_strings) - 1, tensor_values_type, data_type)

    def bench_single(self, num, tensor_values_type, data_type):
        self.bench_range(num, num, tensor_values_type, data_type)

    def bench_range(self, springer_start, springer_end, tensor_values_type, data_type):
        correct_count = 0

        for i in range(springer_start, springer_end + 1):
            print('----- CONTRACTION SPRINGER', i, '-----')
            print()
            print(self.einsum_strings_full[i])

            benchmark = Benchmark(self.einsum_strings_full[i], self.einsum_strings[i][0], self.einsum_strings[i][1], self.dim_sizes_dict[i], tensor_values_type, data_type, [[0,1]])
            correct = benchmark.contract_and_bench()

            if(not correct):
                print('!!!!!!!!!!!!!!! INCORRECT RESULT !!!!!!!!!!!!!!!!')
            else:
                print('CORRECT RESULT')
                correct_count += 1
            
            print()
            
        print()
        print(correct_count, '/', springer_end - springer_start + 1, 'correct,', springer_end - springer_start + 1 - correct_count, 'false')
        print()
            
            




