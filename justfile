DECLARATIONS := env("DECLARATIONS", "crates/rth-gen-declarations/Declarations-v2.13.0.yaml")
GEN_DIR := env("GEN_DIR", "target/rth-generated")

test:
    cargo test

clean:
    cargo clean

gen:
    cargo run --locked -p rth-gen -- {{quote(DECLARATIONS)}} {{quote(GEN_DIR)}}

compile-commands output=(justfile_directory() / "target/compile_commands.json"):
    RTH_COMPILE_COMMANDS={{quote(output)}} cargo check --locked -p rth-sys
