fn main() {
    cc::Build::new()
        .file("runtime/at_runtime.c")
        .opt_level(3)
        .define("NDEBUG", None)
        .compile("at_runtime");

    println!("cargo:rerun-if-changed=runtime/at_runtime.c");
    println!("cargo:rerun-if-changed=runtime/at.h");
}