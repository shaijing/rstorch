test: .FORCE
	cargo test

clean: .FORCE
	cargo clean

DECLARATIONS ?= third_party/pytorch/Declarations-v2.13.0.yaml
GEN_DIR ?= target/tch-generated

gen: .FORCE
	cargo run --locked -p tch-gen -- "$(DECLARATIONS)" "$(GEN_DIR)"

.FORCE:
