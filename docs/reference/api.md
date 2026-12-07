# Python API

The public Python surface. The API is experimental and may change between revisions.

::: pytensor_mojo.sample
    options:
      members: [sample, raw_to_datatree, find_sampler]

::: pytensor_mojo.ndlinker
    options:
      members: [compile_model_capi, CapiModel, flat_logp_grad, MOJO_ND, MojoNDLinker]

::: pytensor_mojo.ndcodegen
    options:
      members: [build_library, missing_ops, pack_data]

::: pytensor_mojo.gpucodegen
    options:
      members: [compile_model_gpu, GpuModel]

::: pytensor_mojo.gpu_chains
    options:
      members: [sample_chains, compile_model_chains, ChainModel]
