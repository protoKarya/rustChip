fn main() {
    let sdk = std::env::var("AKIDA_SDK_DIR").unwrap_or_else(|_| {
        "/home/eastgate/.local/lib/python3.10/site-packages/akida".to_string()
    });
    println!("cargo:rerun-if-changed=native/akida_kernel_host.cpp");
    println!("cargo:rerun-if-changed=native/akida_kernel_host.h");
    println!("cargo:rerun-if-env-changed=AKIDA_SDK_DIR");

    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .file("native/akida_kernel_host.cpp")
        .include("native")
        .include(format!("{sdk}/api"))
        .include(format!("{sdk}/engine/api"))
        .include(format!("{sdk}/engine/inc"))
        .compile("akida_kernel_host");

    println!("cargo:rustc-link-search=native={sdk}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{sdk}");
    println!("cargo:rustc-link-arg={sdk}/libakida.so.2");
    println!("cargo:rustc-link-arg=/lib/x86_64-linux-gnu/libsnappy.so.1");
}
