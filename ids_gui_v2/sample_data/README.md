# Sample files ready to upload (GUI -> Upload & Scan)

All rows are real traffic from CICIoT2023 / CIC-IIoT-2025 / GothamDataset2025 and come from data the shipped model never trained on
(leak-free test split). Rows are random picks, not cherry-picked. Categories: benign, ddos, dos, recon, bruteforce, spoofing_mitm, web_attack, malware_botnet.

| file | kind | category | rows | note |
|---|---|---|---|---|
| feature_csv/benign.csv | Feature CSV | benign | 12 | 12 real held-out benign flows from cic-iiot-2025, ciciot2023, gotham2025 (with ground truth) |
| feature_csv/ddos.csv | Feature CSV | ddos | 8 | 8 real held-out ddos flows from cic-iiot-2025, ciciot2023 (with ground truth) |
| feature_csv/dos.csv | Feature CSV | dos | 12 | 12 real held-out dos flows from cic-iiot-2025, ciciot2023, gotham2025 (with ground truth) |
| feature_csv/recon.csv | Feature CSV | recon | 12 | 12 real held-out recon flows from cic-iiot-2025, ciciot2023, gotham2025 (with ground truth) |
| feature_csv/bruteforce.csv | Feature CSV | bruteforce | 12 | 12 real held-out bruteforce flows from cic-iiot-2025, ciciot2023, gotham2025 (with ground truth) |
| feature_csv/spoofing_mitm.csv | Feature CSV | spoofing_mitm | 8 | 8 real held-out spoofing_mitm flows from cic-iiot-2025, ciciot2023 (with ground truth) |
| feature_csv/web_attack.csv | Feature CSV | web_attack | 8 | 8 real held-out web_attack flows from cic-iiot-2025, ciciot2023 (with ground truth) |
| feature_csv/malware_botnet.csv | Feature CSV | malware_botnet | 12 | 12 real held-out malware_botnet flows from cic-iiot-2025, ciciot2023, gotham2025 (with ground truth) |
| feature_csv/all_categories_mixed.csv | Feature CSV | all categories | 84 | every category, all three datasets, shuffled (with ground truth) |
| raw/ciciot2023/ciciot2023_benign.csv | Raw CICIoT2023 | benign | 5 | 5 rows of the official CICIoT2023 test file, original columns |
| raw/ciciot2023/ciciot2023_ddos.csv | Raw CICIoT2023 | ddos | 5 | 5 rows of the official CICIoT2023 test file, original columns |
| raw/ciciot2023/ciciot2023_dos.csv | Raw CICIoT2023 | dos | 5 | 5 rows of the official CICIoT2023 test file, original columns |
| raw/ciciot2023/ciciot2023_recon.csv | Raw CICIoT2023 | recon | 5 | 5 rows of the official CICIoT2023 test file, original columns |
| raw/ciciot2023/ciciot2023_bruteforce.csv | Raw CICIoT2023 | bruteforce | 5 | 5 rows of the official CICIoT2023 test file, original columns |
| raw/ciciot2023/ciciot2023_spoofing_mitm.csv | Raw CICIoT2023 | spoofing_mitm | 5 | 5 rows of the official CICIoT2023 test file, original columns |
| raw/ciciot2023/ciciot2023_web_attack.csv | Raw CICIoT2023 | web_attack | 5 | 5 rows of the official CICIoT2023 test file, original columns |
| raw/ciciot2023/ciciot2023_malware_botnet.csv | Raw CICIoT2023 | malware_botnet | 5 | 5 rows of the official CICIoT2023 test file, original columns |
| raw/ciciot2023/ciciot2023_all_categories.csv | Raw CICIoT2023 | all categories | 40 | all categories from the official CICIoT2023 test file, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_benign.csv | Raw CIC-IIoT-2025 | benign | 5 | 5 rows from held-out time blocks of CIC-IIoT-2025, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_ddos.csv | Raw CIC-IIoT-2025 | ddos | 5 | 5 rows from held-out time blocks of CIC-IIoT-2025, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_dos.csv | Raw CIC-IIoT-2025 | dos | 5 | 5 rows from held-out time blocks of CIC-IIoT-2025, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_recon.csv | Raw CIC-IIoT-2025 | recon | 5 | 5 rows from held-out time blocks of CIC-IIoT-2025, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_bruteforce.csv | Raw CIC-IIoT-2025 | bruteforce | 5 | 5 rows from held-out time blocks of CIC-IIoT-2025, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_spoofing_mitm.csv | Raw CIC-IIoT-2025 | spoofing_mitm | 5 | 5 rows from held-out time blocks of CIC-IIoT-2025, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_web_attack.csv | Raw CIC-IIoT-2025 | web_attack | 5 | 5 rows from held-out time blocks of CIC-IIoT-2025, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_malware_botnet.csv | Raw CIC-IIoT-2025 | malware_botnet | 5 | 5 rows from held-out time blocks of CIC-IIoT-2025, original columns |
| raw/cic_iiot_2025/cic_iiot_2025_all_categories.csv | Raw CIC-IIoT-2025 | all categories | 40 | all categories from held-out time blocks, original columns |
| raw/gotham_packets/gotham_packets_benign.csv | Raw Gotham packets | benign | 16 | 16 raw packets -> 8 complete benign flow(s) (held-out capture files) |
| raw/gotham_packets/gotham_packets_dos.csv | Raw Gotham packets | dos | 8 | 8 raw packets -> 4 complete dos flow(s) (held-out capture files) |
| raw/gotham_packets/gotham_packets_recon.csv | Raw Gotham packets | recon | 23 | 23 raw packets -> 4 complete recon flow(s) (held-out capture files) |
| raw/gotham_packets/gotham_packets_bruteforce.csv | Raw Gotham packets | bruteforce | 54 | 54 raw packets -> 4 complete bruteforce flow(s) (held-out capture files) |
| raw/gotham_packets/gotham_packets_malware_botnet.csv | Raw Gotham packets | malware_botnet | 12 | 12 raw packets -> 4 complete malware_botnet flow(s) (held-out capture files) |
| raw/gotham_packets/gotham_packets_all_categories.csv | Raw Gotham packets | all categories | 113 | complete flows of all available categories (held-out capture files) |
