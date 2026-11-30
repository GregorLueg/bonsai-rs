# AnnData

Sanity and Bonsai straight off an `AnnData` layer, as `bs.anndata.bonsai` and
`bs.anndata.sanity`. Needs the `anndata` extra: `uv add 'bonsai-rs[anndata]'`.
Nothing is written back to `adata`; both return a frozen record with the cell
and gene names attached.

::: bonsai_rs._anndata
    options:
      show_root_heading: false
      members:
        - bonsai
        - sanity
        - AnnDataBonsai
        - AnnDataSanity
