"""The second, wider kind of bill: more items, longer prices, more names and more layouts.

The first model wrote too few rows on most longer bills, dropped a digit from most longer prices and
swapped new names for ones it knew. It had only ever seen 2 to 8 items, prices below 1,000 and 70
names, so it learned those limits as if they were rules.
"""
from khata.data import vocab as v

FIRST = [
    "Paneer", "Aloo", "Gobi", "Masala", "Butter", "Tandoori", "Veg", "Chicken", "Egg", "Dal", "Jeera",
    "Garlic", "Onion", "Tomato", "Corn", "Mushroom", "Palak", "Methi", "Matar", "Malai", "Shahi",
    "Kesar", "Mango", "Banana", "Apple", "Sweet", "Salted", "Spicy", "Dry", "Fresh", "Cold", "Hot",
    "Special", "Mini", "Jumbo", "Double", "Cheese", "Chilli", "Pepper", "Coriander", "Mint", "Ginger",
    "Steel", "Plastic", "Cotton", "Paper", "Copper", "Wooden", "Blue", "Red", "Green", "Black", "White",
    "Moong", "Urad", "Wheat", "Maida", "Sooji", "Kabuli", "Achari", "Afghani", "Amritsari",
]
SECOND = [
    "Roll", "Curry", "Naan", "Paratha", "Dosa", "Biryani", "Pulao", "Tikka", "Kofta", "Sandwich",
    "Burger", "Pizza", "Pakoda", "Cutlet", "Soup", "Salad", "Juice", "Shake", "Tea", "Coffee", "Lassi",
    "Rice", "Roti", "Kulcha", "Thali", "Combo", "Fry", "Masala", "Bhurji", "Chaat", "Kebab", "Halwa",
    "Barfi", "Ladoo", "Cake", "Pastry", "Bun", "Toast", "Papad", "Chutney", "Sauce", "Powder", "Seeds",
    "Flour", "Oil", "Bottle", "Box", "Plate", "Glass", "Spoon", "Bag", "Cloth", "Towel", "Shirt",
    "Cable", "Bulb", "Lamp", "Fan", "Chair", "Table", "Pipe", "Tape", "Paint", "Brush", "Lock", "Wire",
]
PACKS = ["50g", "100g", "200g", "250g", "500g", "1kg", "2kg", "5kg", "10kg", "200ml", "500ml", "1L",
         "2L", "5L", "Small", "Large", "Half", "Full"]
SYLLABLES = ["ka", "ri", "mo", "tan", "vel", "su", "pra", "ni", "dor", "sha", "lem", "bi", "gar", "to",
             "chi", "mun", "ra", "pel", "ju", "das", "ne", "kor", "wa", "lin", "ze", "ba", "thu", "ro"]

# Test sets that go one step beyond this training data. No word below is ever used in training.
FAR_ITEMS = [
    "Rasmalai", "Thepla", "Khakhra", "Momos", "Sev Puri", "Coconut Water", "Ragi Mudde", "Appam",
    "Sabudana Khichdi", "Avial", "Thukpa", "Litti Chokha", "Handvo", "Undhiyu", "Pongal", "Kulfi",
    "Falooda", "Thandai", "Phenyl", "Broom", "Bucket", "Candles", "Hair Comb", "Battery", "Sponge",
    "Envelope", "Stapler", "Umbrella", "Honey", "Oats", "Vermicelli", "Pickle", "Turmeric", "Cumin",
    "Cashew", "Raisins", "Almonds", "Scissors", "Mirror", "Kettle",
]
FAR_FONTS = [*v.OOD_FONTS, "STIXGeneral"]
FAR_ORDERS = [("sno", "qty", "name", "rate", "amount"), ("qty", "rate", "name", "amount")]
FAR_WORDS = [{"sno": "S.N", "name": "Article", "qty": "Units", "rate": "Cost", "amount": "Sum",
              "subtotal": "Net Value", "total": "To Pay"}]
KNOWN = {w.lower() for name in v.ITEMS for w in name.split()}
HELD_OUT = {w.lower() for name in [*FAR_ITEMS, *v.OOD_ITEMS] for w in name.split()} - KNOWN

FONTS = [*v.FONTS, "DejaVuSans", "DejaVuSansMono", "DejaVuSerif"]
# The column orders of the five first layouts. The order of the old unseen layout stays unseen.
ORDERS = [("name", "qty", "rate", "amount"), ("sno", "name", "qty", "rate", "amount"),
          ("qty", "name", "rate", "amount"), ("name", "rate", "qty", "amount")]


def train_name(rng):
    """A known item, two words put together, or a word that does not exist, often with a pack size."""
    while True:
        style = rng.random()
        if style < 0.3:
            return rng.choice(v.ITEMS)
        if style < 0.65:
            name = f"{rng.choice(FIRST)} {rng.choice(SECOND)}"
        else:
            name = " ".join("".join(rng.choices(SYLLABLES, k=rng.randint(2, 3))).capitalize()
                            for _ in range(rng.randint(1, 2)))
        if rng.random() < 0.3:
            name += f" {rng.choice(PACKS)}"
        if len(name) <= 20 and not HELD_OUT & set(name.lower().split()) and name not in v.OOD_ITEMS:
            return name


def far_name(rng):
    return rng.choice(FAR_ITEMS)


def pick_items(rng, spec):
    """(name, rate in rupees) for every row. All names on a bill are different."""
    names, n = [], rng.randint(*spec["n_items"])
    while len(names) < n:
        name = spec["name"](rng)
        if name not in names:
            names.append(name)
    # Every length of price is equally common, on its own or mixed with others on the same bill.
    low, high = spec["digits"]
    lengths = [rng.randint(low, high)] if rng.random() < 0.5 else range(low, high + 1)
    rates = []
    for _ in names:
        d = rng.choice(lengths)
        rate = rng.randrange(10 ** (d - 1), 10 ** d)
        rates.append(rate - rate % 5 if rng.random() < 0.5 else rate)
    return list(zip(names, rates, strict=True))


def random_layout(rng, spec):
    """Column positions are decided later, when the width of every column is known."""
    return {"order": rng.choice(spec["orders"]), "gaps": [rng.uniform(0.2, 1) for _ in range(4)],
            "title": rng.choice(["center", "left", "banner"]),
            "rule": rng.choice(["solid", "dashed", "box"]), "summary_x": rng.randint(30, 220),
            "decimals": rng.random() < 0.5}


def random_words(rng, spec):
    """Every heading is chosen on its own, so the four fixed sets become thousands."""
    return {field: rng.choice(spec["words"])[field] for field in spec["words"][0]}
