# Migration status

The external package is organized as a vertical MuJoCo Manager-Based slice. The first
three commits establish the installable package, task semantics, model-pool/materializer
and cache ownership. Runtime assets are cold-path only and are resolved under the user
cache. No Isaac backend or 4096x6 capacity claim is made.
