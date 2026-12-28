#!/usr/bin/env python3
"""Install pinned official Intel oneAPI 2026.2 package payloads on Arch Linux."""

import concurrent.futures
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

ONEAPI_VERSION = "2026.2"
ONEAPI_SOURCE = "https://apt.repos.intel.com/oneapi/"
ONEAPI_PACKAGES = [
    ("pool/main/intel-deep-learning-essentials-2026.2-2026.2.0-631_amd64.deb", "ebaa06b46a9bbfcd3ff5d71a8f2117e2d75a3e27cab999502630d5e2a4ed66f1"),
    ("pool/main/intel-oneapi-ccl-devel-2022.2-2022.2.0-433_amd64.deb", "77237779f8f26e02e1ba1a471c9540a7d82131d21c4880449d057bd78be90b5d"),
    ("pool/main/intel-oneapi-ccl-2022.2-2022.2.0-433_amd64.deb", "9de35644291926433d9b740bfef9659682cef5334f618a14760fb33667b8bb58"),
    ("pool/main/intel-oneapi-libfabric-2.6.13-112_amd64.deb", "683b59d6e367844eeccda06cc8bce0546619aab9927eb635cef6d98a4c6d1463"),
    ("pool/main/intel-oneapi-libfabric-2.6-2.6.13-112_amd64.deb", "c15459f2e7f4cf633baa574f95e72454dc91f227809a85498d1339c34db8889a"),
    ("pool/main/intel-oneapi-common-vars-2026.2.0-35_all.deb", "140f3dfd691ff17aa469a9a9bbe1b6974032c5837de79dc611e7aa1226802dc3"),
    ("pool/main/intel-oneapi-common-oneapi-vars-2026.2-2026.2.0-35_all.deb", "fcc7b4055a55516710a8b2b357b3206027e9be9dbc51099f14ac2a1df70c45c8"),
    ("pool/main/intel-oneapi-common-licensing-2026.2-2026.2.0-35_all.deb", "f1da87cea082d27843658905e18e8946ae6a89f8130d0b676358e12ca85c84e6"),
    ("pool/main/intel-oneapi-dev-utilities-2026.2-2026.2.0-51_amd64.deb", "c1d2e0ae9b728d3f229e43504a657c0fab6f2478e102f275e6bd9105cba824b2"),
    ("pool/main/intel-oneapi-dev-utilities-eclipse-cfg-2026.2-2026.2.0-51_all.deb", "ce4943d5fee5eef5508427d116ee57f75615a67b50e27aaf250624eb8060c11b"),
    ("pool/main/intel-pti-dev-1.2-1.2.0-71_amd64.deb", "6c6640d939a36a2f80d5c8a745d3557ef2757c00c169f29a8a76d778921b0e64"),
    ("pool/main/intel-pti-1.2-1.2.0-71_amd64.deb", "405ffe5806d15f09cb5040979edaebf6d6efd595eeb62c6110ee849174a80625"),
    ("pool/main/intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2-2026.2.0-863_amd64.deb", "4dd258b182f137080f95bb9aef0df32c3569d0ce405f409cffef5a6d2ad9f495"),
    ("pool/main/intel-oneapi-umf-1.2-1.2.0-116_amd64.deb", "30c0d5d41814098882ce0e8ce5173d6f32bf159b6593aebf76db2f05b65b25a2"),
    ("pool/main/intel-oneapi-tcm-1.6-1.6.0-178_amd64.deb", "c5daf94c0a1147e472fad8ce301008d9336179f1565ac94de9f2ea94268c19b5"),
    ("pool/main/intel-oneapi-tbb-2023.2-2023.2.0-492_amd64.deb", "c7f46ffe15bfe2312804c0fff1c99cba0ddbaf9d19cbfaf07d83ee131904c33d"),
    ("pool/main/intel-oneapi-compiler-shared-runtime-2026.2-2026.2.0-863_amd64.deb", "fdb13eb410afec2214b20bc8b9296ec4e9e61c41d5aeda268de40e9b37354b87"),
    ("pool/main/intel-oneapi-openmp-2026.2-2026.2.0-863_amd64.deb", "1b687b71bb33048ef40886b0c3b10224460d3c35e0226e6358ef283d2ecb1601"),
    ("pool/main/intel-oneapi-openmp-common-2026.2-2026.2.0-863_all.deb", "a3f8d9740c12af67582a8c8af4eb96e11ab7847bc00d1d50472b9c64fc3a5164"),
    ("pool/main/intel-oneapi-mkl-devel-2026.2-2026.2.0-881_amd64.deb", "4970b03c9852cbb41c7dd6172a0eed7e973b107a5fa447a5544849c1f64b1ae9"),
    ("pool/main/intel-oneapi-mkl-classic-devel-2026.2-2026.2.0-881_amd64.deb", "b8d8dcb4d5efd9b4ce93b729dc20ced172d82c253a47298a8db493b7cb24a802"),
    ("pool/main/intel-oneapi-mkl-cluster-devel-2026.2-2026.2.0-881_amd64.deb", "07d7a5ccf45bbf23315a7a28d946ab68f50dabfb0fe72cc5a5049f97d6907681"),
    ("pool/main/intel-oneapi-mkl-cluster-2026.2-2026.2.0-881_amd64.deb", "7451eb75ed78bad6ce6586d6ed1f0df3c25aa92f0af23442c1f5bc38a3c8b655"),
    ("pool/main/intel-oneapi-mkl-core-2026.2-2026.2.0-881_amd64.deb", "a482957e8c7e93ba8ad454c5f901e240ce30fb091cd8b17e094021cfba79f7a2"),
    ("pool/main/intel-oneapi-mkl-core-devel-2026.2-2026.2.0-881_amd64.deb", "fe1bdc90e0e1b3f36a34b5f4daa80a4991420466f8ea935956960728a4242fef"),
    ("pool/main/intel-oneapi-mkl-classic-include-2026.2-2026.2.0-881_amd64.deb", "dfa0d17d2e0035f6a871f725e5b389f2c9ba9ef1f4f12d4f72b08a137f326c7a"),
    ("pool/main/intel-oneapi-mkl-sycl-devel-2026.2-2026.2.0-881_amd64.deb", "efaf20421e97d2119da75b6c8febc330c91301c127991a4f7af14e6450775eea"),
    ("pool/main/intel-oneapi-mkl-sycl-2026.2-2026.2.0-881_amd64.deb", "fd776315f767ad1bfc6abe372c789a7f45f539aa3216dbcd6d1a971265b8c175"),
    ("pool/main/intel-oneapi-mkl-sycl-data-fitting-2026.2-2026.2.0-881_amd64.deb", "3ebd218d852a76f658ac6e599e411dbbe3369df53de17238137c897e2a64f3e5"),
    ("pool/main/intel-oneapi-mkl-sycl-stats-2026.2-2026.2.0-881_amd64.deb", "3b18f88702bc7a0e81710b0577e6f0ca2b0f21dcc01b6565a6e446c3ec7faa8c"),
    ("pool/main/intel-oneapi-mkl-sycl-rng-2026.2-2026.2.0-881_amd64.deb", "e56b089f28e26a777cfea22be2fce11fad5ca00946a435e5af73e3f5f87100b7"),
    ("pool/main/intel-oneapi-mkl-sycl-vm-2026.2-2026.2.0-881_amd64.deb", "80a42c00a571b05de3a4919c77630e9cb19599b309eef20825940f40c423d517"),
    ("pool/main/intel-oneapi-mkl-sycl-sparse-2026.2-2026.2.0-881_amd64.deb", "5a4af02d3b85ce8c15b3c2589d5d9e14ded1a68f484120a52d9b0b4019001b2e"),
    ("pool/main/intel-oneapi-mkl-sycl-blas-2026.2-2026.2.0-881_amd64.deb", "32cc91bc6fe3f60cb816af48ef47ed38a267c0c49d57dc66e8c42e394763e17a"),
    ("pool/main/intel-oneapi-mkl-sycl-dft-2026.2-2026.2.0-881_amd64.deb", "2b6b3c52461525fb19fcfb2a755d25f6e8ce1a61086efafcf02f96aa14ad3eed"),
    ("pool/main/intel-oneapi-mkl-sycl-lapack-2026.2-2026.2.0-881_amd64.deb", "08775dadcd49456dd3dc7881956dfb8371fa713fd378e8687e4e53a5f8faa7e2"),
    ("pool/main/intel-oneapi-mkl-sycl-include-2026.2-2026.2.0-881_amd64.deb", "5dce31986ef4cc28810e762ff40b4d22496daab056d728aec32ef69da45893bf"),
    ("pool/main/intel-oneapi-libdpstd-devel-2022.14-2022.14.0-154_amd64.deb", "f7a70190226fd0c8f524cae72d25a28728c9c6d135799441aa074fc082bc0593"),
    ("pool/main/intel-oneapi-compiler-dpcpp-cpp-2026.2-2026.2.0-863_amd64.deb", "37f2173e62e9b73ae1069c6f509597baf68c145f321d21406c6d155f513fc396"),
    ("pool/main/intel-oneapi-dpcpp-cpp-2026.2-2026.2.0-863_amd64.deb", "fb4f0b9d380000d7cd62c44751f7326c10458ee28868a3fcb7bddc1919fbff61"),
    ("pool/main/intel-oneapi-tbb-devel-2023.2-2023.2.0-492_amd64.deb", "777cacd1837fda085c5e7bfe0f850c468f897f4db322f35cbb3b9a74b7657e74"),
    ("pool/main/intel-oneapi-compiler-shared-2026.2-2026.2.0-863_amd64.deb", "6d8b93fd075bb0956862d0a52620c8b08bb32179aac85225a3078399c94a41ca"),
    ("pool/main/intel-oneapi-dpcpp-debugger-2026.2-2026.2.0-138_amd64.deb", "3851bbe2ab1f1178b23844cf1c816e3103e669feb4599d266ccd3469eb1fffaf"),
    ("pool/main/intel-oneapi-compiler-shared-common-2026.2-2026.2.0-863_all.deb", "cbc2f1282f03ae7b991698ce33035b496af085b1fee5e9a95d0a40720f838a79"),
    ("pool/main/intel-oneapi-compiler-dpcpp-cpp-common-2026.2-2026.2.0-863_all.deb", "316a28082f9f3f5553c8810db7084fffd704f7ec39b8208c601b434cddef1767"),
    ("pool/main/intel-oneapi-icc-eclipse-plugin-cpp-2026.2-2026.2.0-863_all.deb", "2442a3965f65f094b4a90991dfeb7846fd62269a634a4ec08b9acd1716c6ffd5"),
    ("pool/main/intel-oneapi-compiler-cpp-eclipse-cfg-2026.2-2026.2.0-863_all.deb", "6e9ab2b98bb7ebab3c1126474f71b3cc7963206c6925992766993b3bc5c5516b"),
    ("pool/main/intel-oneapi-compiler-dpcpp-eclipse-cfg-2026.2-2026.2.0-863_all.deb", "6fdc365dd030f20e732cfe212e03484124ce4c595ebeacb22db0e055a043eacd"),
    ("pool/main/intel-oneapi-tlt-2026.2-2026.2.0-30_amd64.deb", "61e74c9fa7ba2a5ba56ff3d9356c555c0022ffe29aa9b61f47f53d31effba587"),
    ("pool/main/intel-deep-learning-essentials-getting-started-2026.2-2026.2.0-631_all.deb", "db0d28c6d85deb66846018dfb74c4dd092a846ad7baf82841a4d4c093f949082"),
    ("pool/main/intel-deep-learning-essentials-env-2026.2-2026.2.0-631_all.deb", "f08f5e4dc598e7dc927b39297efa39f3c151982870bea3dac69ea3f340b4bae4"),
]


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "intel-oneapi" / ONEAPI_VERSION
    cache.mkdir(parents=True, exist_ok=True)

    def download(entry: tuple[str, str]) -> Path:
        filename, expected = entry
        target = cache / Path(filename).name
        if not target.exists() or checksum(target) != expected:
            partial = target.with_suffix(".partial")
            subprocess.run(
                [
                    "curl", "--fail", "--location", "--retry", "3",
                    "--silent", "--show-error", "--proto", "=https",
                    "--output", str(partial),
                    ONEAPI_SOURCE + filename,
                ],
                check=True,
            )
            if checksum(partial) != expected:
                raise RuntimeError(f"SHA256 mismatch: {target.name}")
            partial.replace(target)
        return target

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        packages = list(pool.map(download, ONEAPI_PACKAGES))

    with tempfile.TemporaryDirectory(prefix="intel-oneapi-") as temporary:
        staging = Path(temporary)
        root = staging / "root"
        root.mkdir()
        for package in packages:
            members = subprocess.check_output(["bsdtar", "-tf", str(package)], text=True).splitlines()
            payload = next(name for name in members if name.startswith("data.tar"))
            archive = staging / "payload.tar"
            with archive.open("wb") as stream:
                subprocess.run(["bsdtar", "-xOf", str(package), payload], stdout=stream, check=True)
            subprocess.run(["bsdtar", "-xf", str(archive), "-C", str(root)], check=True)

        oneapi = root / "opt/intel/oneapi"
        for component in oneapi.iterdir():
            if not component.is_dir():
                continue
            versions = [p for p in component.iterdir() if p.is_dir() and p.name[0].isdigit()]
            if len(versions) == 1:
                latest = component / "latest"
                if not latest.exists() and not latest.is_symlink():
                    latest.symlink_to(versions[0].name)
        compiler = oneapi / "compiler" / ONEAPI_VERSION / "bin/icpx"
        if not compiler.is_file():
            raise RuntimeError("oneAPI packages did not contain the requested compiler")
        privileged = [] if os.geteuid() == 0 else ["sudo"]
        subprocess.run([*privileged, "mkdir", "-p", "/opt/intel/oneapi"], check=True)
        subprocess.run([*privileged, "cp", "-a", str(oneapi) + "/.", "/opt/intel/oneapi/"], check=True)
    subprocess.run([f"/opt/intel/oneapi/compiler/{ONEAPI_VERSION}/bin/icpx", "--version"], check=True)


if __name__ == "__main__":
    main()
