---
doc_id: KB-WIFI-002
title: Wi-Fi error codes and common problems
category: wifi
version: "1.4"
effective_date: 2025-04-02
status: current
source: synthetic
---

# Wi-Fi error codes and common problems

Office Wi-Fi shows these codes on the sign-in page or in the device's network details.

## WIFI-101: Certificate not trusted

**Cause:** the device does not recognise the Wi-Fi server certificate, or the certificate name is not `radius.kestrel.example`.

1. Check the certificate name. If it is `radius.kestrel.example`, accept it and connect.
2. If the name is anything else, do **not** enter your password. Someone may be imitating the office network.
3. Report it with a ticket in category **Wi-Fi**, priority **High**, and include the network name and your location in the office.

## WIFI-102: Authentication failed

**Cause:** wrong password. Most often the device is still using your old password after a password change.

1. Forget the KR-Corp network on the device.
2. Connect again and enter your current password.
3. Check all your devices: an old phone or tablet with the old password can keep failing in the background and lock your account (KB-PWD-005).

## WIFI-204: Connected, no internet

**Cause:** the device joined the network but did not get an IP address.

1. Turn Wi-Fi off and on again.
2. Forget the network and connect again.
3. Restart the device.
4. If several people near you have the same problem, check the service status page for a Wi-Fi outage.

## WIFI-310: Device not registered

**Cause:** a personal device tried to join KR-Corp or KR-Devices without registration.

**Fix:** register the device (KB-WIFI-004) and join **KR-Devices**, or use **KR-Guest** for internet only. Personal devices are never allowed on KR-Corp.

## Common questions

**Do I need the VPN on KR-Corp?** No. KR-Corp is already inside the company network.

**Can I use the VPN on hotel Wi-Fi?** Yes. First accept the hotel's login page in a browser, then start Kestrel Connect. If the VPN shows `VPN-408`, try a phone hotspot.

**Wi-Fi is slow in the meeting room.** Move closer to the door or the corridor, where the access points are. Report rooms with weak signal in a ticket so they can be checked.
