"""Names, prices, fonts and layouts. Everything marked OOD is never used in training."""

ITEMS = [
    "Paneer Tikka", "Butter Naan", "Dal Makhani", "Masala Chaas", "Veg Biryani", "Jeera Rice",
    "Aloo Paratha", "Masala Dosa", "Idli Sambar", "Filter Coffee", "Gulab Jamun", "Raita",
    "Chole Bhature", "Samosa", "Tandoori Roti", "Palak Paneer", "Malai Kofta", "Sweet Lassi",
    "Pav Bhaji", "Vada Pav", "Egg Curry", "Chicken Curry", "Mix Veg", "Green Salad",
    "Atta 1kg", "Toor Dal 1kg", "Sugar 1kg", "Milk 500ml", "Bread", "Tea 250g", "Soap", "Biscuits",
]
SHOPS = [
    "SHARMA BHOJANALAYA", "HOTEL ANNAPURNA", "GUPTA STORES", "SRI KRISHNA CAFE", "PUNJABI DHABA",
    "NEW DELHI SWEETS", "BALAJI RESTAURANT", "APNA KIRANA", "GANESH PROVISION", "ROYAL KITCHEN",
]
OOD_ITEMS = [
    "Hakka Noodles", "Fish Fry", "Rasgulla", "Upma", "Uttapam", "Kadhai Paneer", "Mutton Korma",
    "Lemon Soda", "Poha", "Rajma Chawal", "Basmati 5kg", "Ghee 500ml", "Shampoo", "Detergent",
]
OOD_SHOPS = ["MEHTA FAMILY MART", "COASTAL SPICE", "CITY SUPER BAZAAR", "TASTE OF KOLKATA"]

FONTS = ["PT_Sans-Web", "Lato", "CourierPrime", "IBMPlexMono"]
OOD_FONTS = ["Poppins", "CrimsonText", "VT323"]

# Columns are (field, x position, alignment). The paper is 512 x 512.
LAYOUTS = {
    "restaurant": {
        "columns": [("name", 24, "l"), ("qty", 300, "r"), ("rate", 390, "r"), ("amount", 488, "r")],
        "heads": {"name": "Item", "qty": "Qty", "rate": "Rate", "amount": "Amt"},
        "labels": {"subtotal": "Subtotal", "total": "TOTAL"},
        "title": "center", "rule": "solid", "summary_x": 250, "decimals": False,
    },
    "thermal": {
        "columns": [("name", 40, "l"), ("qty", 272, "r"), ("rate", 366, "r"), ("amount", 474, "r")],
        "heads": {"name": "ITEM", "qty": "QTY", "rate": "PRICE", "amount": "TOTAL"},
        "labels": {"subtotal": "Sub Total", "total": "Grand Total"},
        "title": "center", "rule": "dashed", "summary_x": 200, "decimals": True,
    },
    "invoice": {
        "columns": [("sno", 24, "l"), ("name", 62, "l"), ("qty", 284, "r"), ("rate", 379, "r"),
                    ("amount", 488, "r")],
        "heads": {"sno": "No", "name": "Description", "qty": "Qty", "rate": "Rate",
                  "amount": "Amount"},
        "labels": {"subtotal": "Taxable Value", "total": "Net Payable"},
        "title": "left", "rule": "box", "summary_x": 190, "decimals": True,
    },
}
OOD_LAYOUTS = {
    "banner": {
        "columns": [("qty", 50, "r"), ("name", 80, "l"), ("rate", 380, "r"), ("amount", 484, "r")],
        "heads": {"qty": "Nos", "name": "Particulars", "rate": "Per Unit", "amount": "Rs."},
        "labels": {"subtotal": "Items Total", "total": "Bill Amount"},
        "title": "banner", "rule": "solid", "summary_x": 80, "decimals": False,
    },
}
