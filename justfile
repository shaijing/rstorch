DECLARATIONS := env_var_or_default("DECLARATIONS", "crates/tch-gen-declarations/Declarations-v2.13.0.yaml")
GEN_DIR := env_var_or_default("GEN_DIR", "target/tch-generated")

test:
    cargo test

clean:
    cargo clean

gen:
    cargo run --locked -p tch-gen -- {{quote(DECLARATIONS)}} {{quote(GEN_DIR)}}
