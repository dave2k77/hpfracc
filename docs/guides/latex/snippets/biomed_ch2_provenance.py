import hpfracc as hp

prov = hp.config.current_provenance()
print("HPFRACC:", hp.__version__, "Backend:", prov.runtime_target)
print(
    "Devices:", prov.config.get("jax_devices"),
    "x64:", prov.config.get("jax_enable_x64"),
)
print("Notice:", hp.brain.NON_CLINICAL_DISCLAIMER)
