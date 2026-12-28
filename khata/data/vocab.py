"""Names, prices, fonts and layouts. Everything marked OOD is never used in training."""

ITEMS = [
    "Paneer Tikka", "Butter Naan", "Dal Makhani", "Masala Chaas", "Veg Biryani", "Jeera Rice",
    "Aloo Paratha", "Masala Dosa", "Idli Sambar", "Filter Coffee", "Gulab Jamun", "Raita",
    "Chole Bhature", "Samosa", "Tandoori Roti", "Palak Paneer", "Malai Kofta", "Sweet Lassi",
    "Pav Bhaji", "Vada Pav", "Egg Curry", "Chicken Curry", "Mix Veg", "Green Salad",
    "Atta 1kg", "Toor Dal 1kg", "Sugar 1kg", "Milk 500ml", "Bread", "Tea 250g", "Soap", "Biscuits",
    "Paneer Roll", "Butter Chicken", "Dal Tadka", "Masala Tea", "Veg Pulao", "Curd Rice",
    "Gobi Paratha", "Plain Dosa", "Medu Vada", "Cold Coffee", "Jalebi", "Papad", "Aloo Tikki",
    "Kachori", "Garlic Naan", "Aloo Gobi", "Shahi Paneer", "Mango Shake", "Misal Pav", "Dhokla",
    "Egg Bhurji", "Chicken Tikka", "Bhindi Fry", "Veg Soup", "Besan 500g", "Chana Dal 1kg",
    "Salt 1kg", "Curd 400g", "Butter 100g", "Rice 5kg", "Toothpaste", "Namkeen 200g",
    "Mustard Oil 1L", "Jam 500g", "Matches", "Agarbatti", "Notebook", "Ball Pen",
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

# Rates in rupees: (from, to, step). Each bill uses one of these ranges.
RATES = [(10, 301, 5), (10, 1000, 5), (10, 1000, 1)]
OOD_RATES = [(1000, 3000, 1)]

FONTS = ["PT_Sans-Web", "Lato", "CourierPrime", "IBMPlexMono"]
OOD_FONTS = ["Poppins", "CrimsonText", "VT323"]

# Columns are (field, x position, alignment). The paper is 512 x 512.
LAYOUTS = {
    "restaurant": {
        "columns": [("name", 24, "l"), ("qty", 300, "r"), ("rate", 390, "r"), ("amount", 488, "r")],
        "title": "center", "rule": "solid", "summary_x": 200, "decimals": False,
    },
    "thermal": {
        "columns": [("name", 40, "l"), ("qty", 270, "r"), ("rate", 369, "r"), ("amount", 480, "r")],
        "title": "center", "rule": "dashed", "summary_x": 150, "decimals": True,
    },
    "invoice": {
        "columns": [("sno", 24, "l"), ("name", 58, "l"), ("qty", 282, "r"), ("rate", 380, "r"),
                    ("amount", 490, "r")],
        "title": "left", "rule": "box", "summary_x": 180, "decimals": True,
    },
    "banner": {
        "columns": [("qty", 62, "r"), ("name", 84, "l"), ("rate", 384, "r"), ("amount", 488, "r")],
        "title": "banner", "rule": "solid", "summary_x": 80, "decimals": False,
    },
    "rate_first": {
        "columns": [("name", 28, "l"), ("rate", 306, "r"), ("qty", 372, "r"), ("amount", 486, "r")],
        "title": "left", "rule": "dashed", "summary_x": 120, "decimals": True,
    },
}
OOD_LAYOUTS = {
    "wholesale": {
        "columns": [("sno", 24, "l"), ("name", 54, "l"), ("rate", 316, "r"), ("qty", 378, "r"),
                    ("amount", 490, "r")],
        "title": "banner", "rule": "box", "summary_x": 40, "decimals": True,
    },
}

# Any words can appear on any layout, so the model has to read them.
WORDS = [
    {"sno": "No", "name": "Item", "qty": "Qty", "rate": "Rate", "amount": "Amt",
     "subtotal": "Subtotal", "total": "TOTAL"},
    {"sno": "Sr", "name": "ITEM", "qty": "QTY", "rate": "PRICE", "amount": "TOTAL",
     "subtotal": "Sub Total", "total": "Grand Total"},
    {"sno": "No", "name": "Description", "qty": "Qty", "rate": "Rate", "amount": "Amount",
     "subtotal": "Taxable Value", "total": "Net Payable"},
    {"sno": "#", "name": "Particulars", "qty": "Nos", "rate": "Price", "amount": "Rs.",
     "subtotal": "Items Total", "total": "Bill Amount"},
]
OOD_WORDS = [
    {"sno": "Sl", "name": "Product", "qty": "Pcs", "rate": "MRP", "amount": "Value",
     "subtotal": "Goods Value", "total": "Amount Due"},
]
