# Results for Qwen/Qwen3.5-4B

## Prediction (KL in nats, window mean, mean over sequences)

| family   |   n |   kl_model |   kl_1hmm |   kl_2hmm |   kl_4hmm |   k_star |
|:---------|----:|-----------:|----------:|----------:|----------:|---------:|
| Arch     |  10 |     0.0172 |    0.0791 |    0.0619 |    0.0404 |   9.0297 |
| Mess3    |  10 |     0.0179 |    0.1753 |    0.0875 |    0.0201 |   4.2644 |
| Strata   |  10 |     0.0136 |    0.0775 |    0.0534 |    0.0209 |   4.8116 |
| Wing     |  10 |     0.0095 |    0.0789 |    0.0528 |    0.0209 |   5.7215 |

## Peak probe R² (median over parametrizations)

| family   |   layer |   random |   contiguous |   heldout_seq |   shuffled_ctl |   dirichlet_ctl |   paper_random |   paper_contiguous |   paper_heldout_seq |
|:---------|--------:|---------:|-------------:|--------------:|---------------:|----------------:|---------------:|-------------------:|--------------------:|
| Arch     |      18 |    0.827 |        0.647 |         0.635 |         -1.989 |          -1.946 |          0.908 |              0.848 |               0.831 |
| Mess3    |      31 |    0.982 |        0.976 |         0.974 |         -2.279 |          -2.268 |          0.987 |              0.982 |               0.977 |
| Strata   |       2 |    0.984 |        0.969 |         0.964 |        -10.06  |         -10.416 |          0.995 |              0.989 |               0.982 |
| Wing     |      19 |    0.993 |        0.98  |         0.983 |         -6.236 |          -6.07  |          0.993 |              0.987 |               0.986 |

Paper values: Balcells et al. (2026), Table 3, Qwen3.5-4B.

## Edits at k = 10, final third of layers

|                                     |   ('kl_target', 'mean') |   ('kl_target', 'sem') |   ('kl_true', 'mean') |   ('kl_true', 'sem') |
|:------------------------------------|------------------------:|-----------------------:|----------------------:|---------------------:|
| ('patch', 'past_consistent')        |                  0.0085 |                 0.0004 |                0.32   |               0.0185 |
| ('patch', 'past_inconsistent')      |                  0.0079 |                 0.0004 |                0.3496 |               0.0187 |
| ('patch', 'random')                 |                  0.1896 |                 0.0108 |                0.1914 |               0.0095 |
| ('probe_dir', 'past_consistent')    |                  0.3482 |                 0.0234 |                0.0215 |               0.0016 |
| ('probe_dir', 'past_inconsistent')  |                  0.3671 |                 0.0229 |                0.0219 |               0.0017 |
| ('probe_dir', 'random')             |                  0.3907 |                 0.0249 |                0.0217 |               0.0017 |
| ('random_dir', 'past_consistent')   |                  0.3841 |                 0.0263 |                0.0207 |               0.0015 |
| ('random_dir', 'past_inconsistent') |                  0.4012 |                 0.0259 |                0.0212 |               0.0016 |
| ('random_dir', 'random')            |                  0.4005 |                 0.0254 |                0.0199 |               0.0015 |
| ('steer', 'past_consistent')        |                  0.0183 |                 0.0019 |                0.2912 |               0.0176 |
| ('steer', 'past_inconsistent')      |                  0.0183 |                 0.0017 |                0.3175 |               0.017  |
| ('steer', 'random')                 |                  0.2347 |                 0.0127 |                0.1597 |               0.0078 |

Unedited model, KL to the true NTP: 0.0191
