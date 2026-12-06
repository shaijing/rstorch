//! LibTorch releases, declaration snapshots, and installation settings.

use std::path::PathBuf;

#[cfg(feature = "codegen")]
use crate::RulePipeline;

/// CPU and CUDA variants of the official LibTorch archives.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LibTorchBuild {
    Cpu,
    Cuda126,
    Cuda128,
    Cuda129,
    Cuda130,
    Cuda132,
    Cuda134,
}

/// Targets with known LibTorch archive naming conventions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LibTorchTarget {
    LinuxX86_64,
    WindowsX86_64,
    WindowsArm64,
    MacosArm64,
}

/// Operating systems supported by the native LibTorch build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LibTorchOs {
    Linux,
    Macos,
    Windows,
}

/// Native build settings resolved from a LibTorch installation.
#[derive(Clone, Debug)]
pub struct LibTorchInstallation {
    pub os: LibTorchOs,
    pub cxx11_abi: String,
    pub cxx_standard: u16,
    pub libtorch_include_dirs: Vec<PathBuf>,
    pub libtorch_lib_dir: PathBuf,
    pub static_link: bool,
}

/// LibTorch release metadata and, after discovery, its installation settings.
#[derive(Clone)]
pub struct LibTorch {
    pub version: LibTorchVersion,
    pub number: &'static str,
    /// Default C++ standard when the installation does not report one.
    pub default_cxx_standard: u16,
    pub installation: Option<LibTorchInstallation>,
    #[cfg(feature = "codegen")]
    pub declarations: &'static str,
    #[cfg(feature = "codegen")]
    compatibility: &'static [fn(&mut RulePipeline)],
    supported_builds: [&'static [LibTorchBuild]; 4],
}

// Generate the version keys and their corresponding registry entries together.
macro_rules! register_libtorch {
    ($($version:ident($number:literal, $cxx_standard:literal) [$($configure:path),* $(,)?] { $($target:ident => [$($build:ident),*]),* $(,)? }),* $(,)?) => {
        /// Releases registered with a declaration snapshot and download metadata.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum LibTorchVersion {
            $($version),*
        }

        /// All registered LibTorch releases.
        pub static LIBTORCH_RELEASES: &[LibTorch] = &[
            $(LibTorch {
                version: LibTorchVersion::$version,
                number: $number,
                default_cxx_standard: $cxx_standard,
                installation: None,
                #[cfg(feature = "codegen")]
                declarations: include_str!(concat!("../declarations/Declarations-v", $number, ".yaml")),
                #[cfg(feature = "codegen")]
                compatibility: &[$($configure),*],
                supported_builds: {
                    let mut builds: [&[LibTorchBuild]; 4] = [&[]; 4];
                    $(builds[LibTorchTarget::$target as usize] = &[$(LibTorchBuild::$build),*];)*
                    builds
                },
            }),*
        ];
    };
}

register_libtorch! {
    V2_11_0("2.11.0", 17) [RulePipeline::add_tensor_metadata_fallbacks] {
        LinuxX86_64 => [Cpu, Cuda126, Cuda128, Cuda129, Cuda130],
        WindowsX86_64 => [Cpu, Cuda126, Cuda128, Cuda130],
        WindowsArm64 => [Cpu],
        MacosArm64 => [Cpu],
    },
    V2_12_0("2.12.0", 20) [] {
        LinuxX86_64 => [Cpu, Cuda126, Cuda130, Cuda132],
        WindowsX86_64 => [Cpu, Cuda126, Cuda130, Cuda132],
        WindowsArm64 => [],
        MacosArm64 => [Cpu],
    },
    V2_13_0("2.13.0", 20) [] {
        LinuxX86_64 => [Cpu, Cuda126, Cuda129, Cuda130, Cuda132],
        WindowsX86_64 => [Cpu, Cuda126, Cuda130, Cuda132],
        WindowsArm64 => [Cpu],
        MacosArm64 => [Cpu],
    },
    V2_15_0("2.15.0", 20) [] {
        LinuxX86_64 => [Cpu, Cuda132, Cuda134],
        WindowsX86_64 => [Cpu, Cuda132, Cuda134],
        WindowsArm64 => [Cpu],
        MacosArm64 => [Cpu],
    },
}

impl LibTorchVersion {
    pub const fn release(self) -> &'static LibTorch {
        &LIBTORCH_RELEASES[self as usize]
    }
}

impl LibTorchBuild {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda126 => "cu126",
            Self::Cuda128 => "cu128",
            Self::Cuda129 => "cu129",
            Self::Cuda130 => "cu130",
            Self::Cuda132 => "cu132",
            Self::Cuda134 => "cu134",
        }
    }
}

impl LibTorchTarget {
    pub fn from_os_arch(os: &str, arch: &str) -> Option<Self> {
        match (os, arch) {
            ("linux", "x86_64") => Some(Self::LinuxX86_64),
            ("windows", "x86_64") => Some(Self::WindowsX86_64),
            ("windows", "aarch64") => Some(Self::WindowsArm64),
            ("macos", "aarch64") => Some(Self::MacosArm64),
            _ => None,
        }
    }
}

impl LibTorch {
    /// Build the shared rule pipeline with this release's compatibility rules.
    #[cfg(feature = "codegen")]
    pub fn rule_pipeline(&self) -> RulePipeline {
        let mut pipeline = RulePipeline::default();
        for configure in self.compatibility {
            configure(&mut pipeline);
        }
        pipeline
    }

    /// Release archives listed at <https://download.pytorch.org/libtorch/>.
    pub const fn supported_builds(&self, target: LibTorchTarget) -> &'static [LibTorchBuild] {
        self.supported_builds[target as usize]
    }

    pub fn archive_url(&self, target: LibTorchTarget, build: LibTorchBuild) -> Option<String> {
        if !self.supported_builds(target).contains(&build) {
            return None;
        }
        let version = self.number;
        let tag = build.tag();
        let filename = match target {
            LibTorchTarget::LinuxX86_64 => {
                format!("libtorch-shared-with-deps-{version}%2B{tag}.zip")
            }
            LibTorchTarget::WindowsX86_64 => {
                format!("libtorch-win-shared-with-deps-{version}%2B{tag}.zip")
            }
            LibTorchTarget::WindowsArm64 => {
                format!("libtorch-win-arm64-shared-with-deps-{version}%2B{tag}.zip")
            }
            LibTorchTarget::MacosArm64 => format!("libtorch-macos-arm64-{version}.zip"),
        };
        Some(format!("https://download.pytorch.org/libtorch/{tag}/{filename}"))
    }
}
