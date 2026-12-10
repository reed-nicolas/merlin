"""VMEM geometry and the instruction bindings for two matrix arithmetic implementations."""

from .config import CONFIG, TILE, VMEM_BYTES, VMEM_BANKS, VMEM_LINE_BYTES, WEIGHT_SLOTS

TILE_MNK = [TILE, TILE, TILE]
WEIGHT = {'field': 'weight_slot', 'selector': 'weight_slot'}
ACC = {'field': 'accumulator', 'selector': 'accumulator'}
RESULT = {'readout': {'dtype': 'bf16.raw', 'bits': 16},
          'application': {'dtype': 'fp32.raw', 'bits': 32}, 'conversion': 'lib.numerics.e4m3.widen_bf16'}

EPILOGUE_FAMILIES = {'add': {'source': 'aten.add.Tensor',
         'stages': [[[['bf16', 'bf16', 'bf16'],
                      [['arith.addf',
                        {'fastmath': '#arith.fastmath<none>'},
                        {},
                        [[['arg', 3, 0], 'bf16'], [['arg', 3, 1], 'bf16']],
                        ['bf16'],
                        []],
                       ['linalg.yield', {}, {}, [[['res', 3, 0, 0], 'bf16']], [], []]]]]],
         'flow': {'inputs': [0, 1], 'input_format': 'result', 'output_format': 'result'},
         'sides': {'0': {'1': {'format': 'result', 'projections': ['identity', 'feature']}},
                   '1': {'0': {'format': 'result', 'projections': ['identity', 'feature']}}}},
 'mul': {'source': 'aten.mul.Tensor',
         'stages': [[[['bf16', 'bf16', 'bf16'],
                      [['arith.mulf',
                        {'fastmath': '#arith.fastmath<none>'},
                        {},
                        [[['arg', 3, 0], 'bf16'], [['arg', 3, 1], 'bf16']],
                        ['bf16'],
                        []],
                       ['linalg.yield', {}, {}, [[['res', 3, 0, 0], 'bf16']], [], []]]]]],
         'flow': {'inputs': [0, 1], 'input_format': 'result', 'output_format': 'result'},
         'sides': {'0': {'1': {'format': 'result', 'projections': ['identity', 'feature']}},
                   '1': {'0': {'format': 'result', 'projections': ['identity', 'feature']}}}},
 'relu': {'source': 'aten.relu.default',
          'stages': [[[['bf16', 'bf16'],
                       [['arith.constant', {'value': '0.000000e+00 : bf16'}, {}, [], ['bf16'], []],
                        ['arith.cmpf',
                         {'predicate': '4 : i64', 'fastmath': '#arith.fastmath<none>'},
                         {},
                         [[['arg', 2, 0], 'bf16'], [['res', 2, 0, 0], 'bf16']],
                         ['i1'],
                         []],
                        ['arith.select',
                         {},
                         {},
                         [[['res', 2, 1, 0], 'i1'], [['res', 2, 0, 0], 'bf16'], [['arg', 2, 0], 'bf16']],
                         ['bf16'],
                         []],
                        ['linalg.yield', {}, {}, [[['res', 2, 2, 0], 'bf16']], [], []]]]]],
          'flow': {'inputs': [0], 'input_format': 'result', 'output_format': 'result'},
          'sides': {'0': {}}}}

SOFTWARE = {'schema': 'merlin.design.sw',
 'target': 'atlas',
 'configuration': CONFIG["parameters"],
 'memories': {'vmem': {'bytes': VMEM_BYTES,
                       'banks': VMEM_BANKS,
                       'row_elements': VMEM_LINE_BYTES,
                       'format': 'operand',
                         'address_unit': {'kind': 'word', 'bytes': 4}}},
 'address_spaces': {'host': {'unit': 'byte', 'bytes_per_unit': 1},
                    'instruction': {'unit': 'word', 'bytes_per_unit': 4},
                    'scalar': {'unit': 'byte', 'bytes_per_unit': 1},
                    'vmem_word': {'unit': 'word', 'bytes_per_unit': 4},
                    'vector': {'unit': 'line', 'bytes_per_unit': VMEM_LINE_BYTES}},
 'mappings': {
     'mxu0_matmul': {
         'operation': 'matmul', 'tile': TILE_MNK, 'reduction': 'fp8_bf16_systolic',
         'operand_storage': 'vmem', 'result_storage': 'vmem', 'transpose_weights': True,
         'weight_slots': WEIGHT_SLOTS, 'result': RESULT,
         'stages': [
             {'role': 'load_weights', 'instruction': 'VMATPUSH_W_MXU0', 'controls': [WEIGHT]},
             {'role': 'first_product', 'instruction': 'VMATMUL_MXU0', 'controls': [WEIGHT, ACC]},
             {'role': 'next_product', 'instruction': 'VMATMUL_ACC_MXU0', 'controls': [WEIGHT, ACC]},
             {'role': 'readout', 'instruction': 'VMATPOP_BF16_MXU0', 'controls': [ACC]},
         ]},
     'mxu1_matmul': {
         'operation': 'matmul', 'tile': TILE_MNK, 'reduction': 'anchored_dot',
         'operand_storage': 'vmem', 'result_storage': 'vmem', 'transpose_weights': True,
         'weight_slots': WEIGHT_SLOTS, 'result': RESULT,
         'stages': [
             {'role': 'load_weights', 'instruction': 'VMATPUSH_W_MXU1', 'controls': [WEIGHT]},
             {'role': 'load_seed', 'instruction': 'VMATPUSH_ABF16_MXU1', 'controls': [ACC]},
             {'role': 'first_product', 'instruction': 'VMATMUL_MXU1', 'controls': [WEIGHT, ACC]},
             {'role': 'next_product', 'instruction': 'VMATMUL_ACC_MXU1', 'controls': [WEIGHT, ACC]},
             {'role': 'readout', 'instruction': 'VMATPOP_BF16_MXU1', 'controls': [ACC]},
         ]}},
 'epilogue_families': EPILOGUE_FAMILIES,
 'readout_bindings': {'mxu1_matmul': {'bf16_scaled': {
     'scale': {'storage': 'tile', 'format': 'result'},
     'bias': {'storage': 'tile', 'format': 'result'},
     'epilogue': {
         'producers': {'atlas.qlinear': {'result': 0, 'operands': 4, 'bias_operand': 4, 'feature_axis': -1},
                       'atlas.qconv2d': {'result': 0, 'operands': 4, 'bias_operand': 4, 'feature_axis': 1}},
         'families': ['add', 'mul', 'relu'],
     },
 }}},
 'programming': {'ingress': 'host_run_csr',
                 'issue_order': 'in_order',
                 'hazard_policy': 'software_scheduled',
                 'retirement': 'scalar_issue_with_asynchronous_engine_completion',
                 'wait_instructions': ['DELAY', 'DMA_WAIT_ANY'],
                 'completion': {'buffers': 'tagged_dma_retirement',
                                'result_ready': {'region': 'examples.designs.atlas.spec.block.dma.DMA.transfer'},
                                'scalar_halt': {'byte_offset': 8,
                                                'mask': 1,
                                                'read': 'examples.designs.atlas.spec.block.host.AtlasHost.csr_read'},
                                'visibility': {'unresolved': {'subject': 'platform_memory_contract',
                                                              'reason': 'Bind the DRAM aperture, cache '
                                                                        'visibility and bus response '
                                                                        'guarantees or error recovery. Drain '
                                                                        'DMA before reset or isolate all '
                                                                        'pre-reset responses, including on '
                                                                        'the reset edge.'}}}},
 'unresolved': ['MREG allocation, register-pair layout and software dependency obligations are not yet '
                'modeled by the public allocation check.',
                'Bind platform memory visibility before claiming completed device execution.']}
