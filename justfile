DECLARATIONS := env_var_or_default("DECLARATIONS", "crates/rth-gen-declarations/Declarations-v2.13.0.yaml")
GEN_DIR := env_var_or_default("GEN_DIR", "target/rth-generated")

test:
    cargo test

clean:
    cargo clean

gen:
    cargo run --locked -p rth-gen -- {{quote(DECLARATIONS)}} {{quote(GEN_DIR)}}
