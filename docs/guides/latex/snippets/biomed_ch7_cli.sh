hpfracc info
hpfracc run-experiment experiments/configs/phantom_criticality_mvp.json \
  --output-dir /tmp/phantom_demo
hpfracc verify-manifest /tmp/phantom_demo/manifest.json
hpfracc validate --suite criticality
