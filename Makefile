test: .FORCE
	cargo test

clean: .FORCE
	cargo clean

gen: .FORCE
	dune exec gen/gen.exe
	rustfmt crates/tch/src/wrappers/tensor_fallible_generated.rs
	rustfmt crates/tch/src/wrappers/tensor_generated.rs
	rustfmt crates/torch-sys/src/c_generated.rs

.FORCE:
