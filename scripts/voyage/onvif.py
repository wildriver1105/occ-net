"""Discover cameras on the boat's RayNet Ethernet even with Wi-Fi as default."""

import ipaddress
import socket
import subprocess
import time
import uuid
from contextlib import suppress
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

RAY = ipaddress.ip_network("198.18.0.0/15")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def interface():
    iface = subprocess.check_output(
        ["/usr/sbin/ipconfig", "getifaddr", "en0"], text=True, stderr=subprocess.DEVNULL
    ).strip()
    if ipaddress.ip_address(iface) not in RAY:
        raise ValueError("RayNet is offline")
    return iface


def discover():
    iface = interface()
    probe = f"""<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"
        xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing"
        xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
        xmlns:n="http://www.onvif.org/ver10/network/wsdl">
        <s:Header><a:MessageID>uuid:{uuid.uuid4()}</a:MessageID>
        <a:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To>
        <a:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</a:Action></s:Header>
        <s:Body><d:Probe><d:Types>n:NetworkVideoTransmitter</d:Types></d:Probe></s:Body></s:Envelope>"""
    found = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind((iface, 0))
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(iface))
        s.settimeout(1.5)
        s.sendto(probe.encode(), ("239.255.255.250", 3702))
        end = time.monotonic() + 2
        while time.monotonic() < end:
            try:
                data, (ip, _) = s.recvfrom(65535)
                if ipaddress.ip_address(ip) not in RAY:
                    continue
                xml = ET.fromstring(data)
                for node in xml.findall(".//{*}ProbeMatch"):
                    if "onvif" in data.decode(
                        errors="ignore"
                    ).lower() and node.findtext("{*}XAddrs"):
                        found[ip] = node.findtext(".//{*}Address") or ip
            except TimeoutError:
                break
            except ET.ParseError:
                continue
    return found


def camera(ip, uid):
    def soap(service, body):
        raw = f"""<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:m="http://www.onvif.org/ver10/media/wsdl" xmlns:t="http://www.onvif.org/ver10/schema"><s:Body>{body}</s:Body></s:Envelope>"""
        req = Request(
            f"http://{ip}/onvif/{service}_service",
            data=raw.encode(),
            headers={"Content-Type": "application/soap+xml; charset=utf-8"},
        )
        with build_opener(ProxyHandler({}), NoRedirect()).open(
            req, timeout=3
        ) as response:
            return ET.fromstring(response.read(1024 * 1024))

    profiles = soap("media", "<m:GetProfiles/>")
    token = escape(profiles.find(".//{*}Profiles").attrib["token"])
    uri = (
        soap(
            "media",
            f"<m:GetStreamUri><m:StreamSetup><t:Stream>RTP-Unicast</t:Stream><t:Transport><t:Protocol>RTSP</t:Protocol></t:Transport></m:StreamSetup><m:ProfileToken>{token}</m:ProfileToken></m:GetStreamUri>",
        ).findtext(".//{*}Uri")
        or ""
    )
    if urlsplit(uri).hostname != ip or urlsplit(uri).scheme != "rtsp":
        raise ValueError()
    with suppress(OSError, ET.ParseError, ValueError):
        uid = (
            soap(
                "device",
                '<GetDeviceInformation xmlns="http://www.onvif.org/ver10/device/wsdl"/>',
            ).findtext(".//{*}SerialNumber")
            or uid
        )
    return {"src": ip, "stableId": uid, "online": True, "info": {"rtsp": uri}}
