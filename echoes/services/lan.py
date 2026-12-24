"""The laptop's addresses on the local network, and the certificate for the phone camera page.

A phone's browser opens its camera only on an https page. A public certificate needs a public web address, which a
laptop on a hotspot does not have, so ECHOES makes its own. The phone therefore warns once that it does not know the
certificate. The private key stays in the store, outside the repository."""
from __future__ import annotations

import datetime as dt
import ipaddress
import os
import re
import socket
from pathlib import Path

VIRTUAL = re.compile(r"vEthernet|WSL|Docker|VMware|VirtualBox|Hyper-V|Loopback|Bluetooth|Tailscale|ZeroTier|\btun|\bdocker|\bveth|\bbr-", re.I)


def _default_ip() -> str | None:
    """The address used for the default route. Connecting a UDP socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # an address reserved for documentation
            return s.getsockname()[0]
        except OSError:
            return None


def networks() -> list[dict]:
    """[{name, ip}] a phone nearby could use, the most likely one first."""
    import psutil

    up = {n for n, s in psutil.net_if_stats().items() if s.isup}
    first, out = _default_ip(), []
    for name, addrs in psutil.net_if_addrs().items():
        if name not in up or VIRTUAL.search(name):
            continue
        for a in addrs:
            if a.family != socket.AF_INET:
                continue
            ip = ipaddress.ip_address(a.address)
            if ip.is_private and not ip.is_loopback and not ip.is_link_local:
                out.append(dict(name=name, ip=a.address))
    return sorted(out, key=lambda n: n["ip"] != first)


def certificate(folder: Path, ips: list[str]) -> tuple[Path, Path, bool]:
    """(certificate, key, made now). A new one is made when an address is missing or it is about to expire."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    crt, key = folder / "phone.crt", folder / "phone.key"
    now, want = dt.datetime.now(dt.timezone.utc), {ipaddress.ip_address(i) for i in ips}
    try:
        old = x509.load_pem_x509_certificate(crt.read_bytes())
        have = set(old.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.IPAddress))
        if want <= have and old.not_valid_after_utc - now > dt.timedelta(days=7) and key.is_file():
            return crt, key, False
    except (OSError, ValueError, x509.ExtensionNotFound):
        pass
    folder.mkdir(parents=True, exist_ok=True)
    k = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ECHOES on this laptop")])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=397))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"), *(x509.IPAddress(i) for i in sorted(want, key=str))]), False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)  # it can never vouch for another site
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False)
            .sign(k, hashes.SHA256()))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    try:
        os.chmod(key, 0o600)
    except OSError:
        pass
    crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return crt, key, True
