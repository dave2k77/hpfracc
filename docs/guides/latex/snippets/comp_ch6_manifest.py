import hpfracc as hp

cfg = hp.config.ExperimentConfig(
    name="quickstart_fode_recovery",
    workflow="fode_recovery",
    seed=11,
    parameters={"n_steps": 21, "train_steps": 60, "rate": -0.8},
    solver_config={
        "dtype": "float32",
        "order": 0.75,
        "weight_evaluation": "stable",
    },
)
manifest = hp.config.run_experiment(
    cfg, output_dir="/tmp/hpfracc_exp_demo", write_plots=True
)
check = hp.config.verify_manifest("/tmp/hpfracc_exp_demo/manifest.json")
print("Config SHA-256:", manifest.config_sha256[:16], "| Valid:", check["valid"])
