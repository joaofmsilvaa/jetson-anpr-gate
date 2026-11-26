"""Map the OCR model's region names (cct_s_v2_global plate config) to ISO 3166 alpha-2."""

REGION_ISO = {
    "Albania": "AL", "Andorra": "AD", "Argentina": "AR", "Armenia": "AM", "Australia": "AU",
    "Austria": "AT", "Azerbaijan": "AZ", "Bahrain": "BH", "Belarus": "BY", "Belgium": "BE",
    "Bosnia and Herzegovina": "BA", "Brazil": "BR", "Bulgaria": "BG", "Cambodia": "KH",
    "Canada": "CA", "Croatia": "HR", "Cyprus": "CY", "Czech Republic": "CZ", "Denmark": "DK",
    "Estonia": "EE", "Finland": "FI", "France": "FR", "Georgia": "GE", "Germany": "DE",
    "Gibraltar": "GI", "Greece": "GR", "Guernsey": "GG", "Hungary": "HU", "Iceland": "IS",
    "Indonesia": "ID", "Ireland": "IE", "Israel": "IL", "Italy": "IT", "Latvia": "LV",
    "Liechtenstein": "LI", "Lithuania": "LT", "Luxembourg": "LU", "Malaysia": "MY", "Malta": "MT",
    "Mexico": "MX", "Moldova": "MD", "Monaco": "MC", "Montenegro": "ME", "Netherlands": "NL",
    "New Zealand": "NZ", "North Macedonia": "MK", "Norway": "NO", "Poland": "PL", "Portugal": "PT",
    "Qatar": "QA", "Romania": "RO", "San Marino": "SM", "Serbia": "RS", "Singapore": "SG",
    "Slovakia": "SK", "Slovenia": "SI", "Spain": "ES", "Sweden": "SE", "Switzerland": "CH",
    "Thailand": "TH", "Turkey": "TR", "United States": "US", "Ukraine": "UA",
    "United Kingdom": "GB", "Vietnam": "VN", "Unknown": "",
}

ISO_REGION = dict((v, k) for k, v in REGION_ISO.items() if v)


def to_iso(region_name):
    """Return the ISO code for a region name, or "" when unknown."""
    return REGION_ISO.get(region_name, "")
