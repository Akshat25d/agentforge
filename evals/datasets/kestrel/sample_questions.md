# Sample questions for the Kestrel documents

Use these to test your RAG system as it grows. Every answer below was checked against the page it points to.

## Files

| File | Pages | Notes |
|---|---|---|
| `Kestrel_AirLink_X200_User_Guide.pdf` | 8 | Setup, light table, security, troubleshooting, specifications table, warranty, returns |
| `Kestrel_Return_and_Refund_Policy.pdf` | 3 | Return window, fees, refunds, exchanges |

Kestrel Home is a fictional company. The contact details are made up.

## Questions with answers (the system should answer and cite the page)

| # | Question | Expected answer | Where it is |
|---|---|---|---|
| 1 | What is the maximum combined Wi-Fi speed of the X200? | Up to 1,800 Mbps (600 Mbps on 2.4 GHz plus 1,200 Mbps on 5 GHz). | User Guide, p. 1; User Guide, p. 6 |
| 2 | How many Gigabit LAN ports does the router have? | Four. | User Guide, p. 1; User Guide, p. 6 |
| 3 | How long should I wait after plugging in the router before the Power light turns solid white? | About 90 seconds. | User Guide, p. 2 |
| 4 | What is the default admin user name, and what address do I open in a browser? | The user name is admin and the address is 192.168.8.1. | User Guide, p. 2; User Guide, p. 2 |
| 5 | What does a blinking amber Internet light mean? | The router cannot reach the internet. Check the modem cable. | User Guide, p. 3 |
| 6 | What does a solid red Power light mean? | A hardware fault. Contact support. | User Guide, p. 3 |
| 7 | How long does WPS pairing mode last? | 2 minutes. | User Guide, p. 3 |
| 8 | When does Night Mode turn the lights off by default? | From 11:00 PM to 6:00 AM. | User Guide, p. 3 |
| 9 | How many devices can use the guest network? | Up to 20 devices at the same time. | User Guide, p. 4 |
| 10 | At what time are firmware updates installed automatically? | At 3:00 AM local time. | User Guide, p. 4 |
| 11 | How do I perform a factory reset? | Press and hold the Reset button with a pin for 10 seconds, until the Power light blinks amber three times. This erases all settings. | User Guide, p. 5 |
| 12 | What is the router's weight and what power adapter does it use? | 420 grams; 12 V, 1.5 A. | User Guide, p. 6; User Guide, p. 6 |
| 13 | What is the warranty period, and does it cover liquid damage? | 24 months from the date of purchase; liquid damage is not covered. | User Guide, p. 7; User Guide, p. 7 |
| 14 | What are the support hours? | Monday to Saturday, 9:00 AM to 6:00 PM India Standard Time; closed on Sundays and national holidays. | User Guide, p. 7 |
| 15 | Where is the serial number printed? | On the underside label, below the QR code. | User Guide, p. 7 |
| 16 | How much free space should I leave around the router? | At least 5 cm. | User Guide, p. 8 |
| 17 | How long do I have to return the router for a refund? | 30 days from delivery. | User Guide, p. 8; Return Policy, p. 1 |
| 18 | How much is deducted from my refund for a change-of-mind return? | A shipping fee of 150 rupees. | Return Policy, p. 2 |
| 19 | What restocking fee applies if the original box is missing? | 10% of the purchase price. | Return Policy, p. 2 |
| 20 | A product arrived faulty 40 days ago. Can I still exchange it? | Yes. Faulty products can be exchanged within 45 days of delivery. | Return Policy, p. 3 |
| 21 | How are cash on delivery orders refunded? | By bank transfer, so the customer provides bank details in the app. | Return Policy, p. 3 |
| 22 | How quickly will the refund arrive, and which document says so? | Within 7 business days after the return passes inspection (stated in both the user guide and the policy). | User Guide, p. 8; Return Policy, p. 3 |

Questions 17 to 22 are the interesting ones: some need two documents, and some need a small calculation or a careful reading of a rule.

## Questions that are NOT in the documents (the system should say it does not know)

| # | Question | Why there is no answer |
|---|---|---|
| 1 | How much does the Kestrel AirLink X200 cost? | The documents do not give a price. |
| 2 | Does the X200 support Wi-Fi 7? | No. It is a Wi-Fi 6 (802.11ax) router, and Wi-Fi 7 is not mentioned. |
| 3 | Does the router have a built-in VPN server? | VPN is not mentioned, so the assistant should say it does not know. |
| 4 | Which colours is the router available in? | Not stated in the documents. |
| 5 | What is the phone number of the Mumbai service centre? | Not stated. Only a general support number is given. |

## Things to watch for when testing

- **Headers and footers:** every page starts with a line like "Kestrel AirLink X200 User Guide Page 3" because the footer is extracted along with the page text. A good pipeline should not let this repeated line dominate search results.
- **Tables:** the light table (page 3) and specifications table (page 6) become plain lines of text. Check that rows still make sense.
- **Two documents, one topic:** returns are described briefly in the guide and in detail in the policy. A good answer can use both and cite both.
