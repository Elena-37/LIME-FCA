import pandas as pd

TARGET = "is_canceled"
SEED = 42

NUMERIC = [
    "lead_time",
    "total_nights",                    
    "adults",                         
    "kids",                         
    "adr",                           
    "previous_cancellations",        
    "previous_bookings_not_canceled",  
    "total_of_special_requests",  
]
CATEGORICAL = [
    "hotel",    
    "deposit_type",     
    "market_segment",  
    "customer_type",   
    "is_repeated_guest",
]
FEATURES = NUMERIC + CATEGORICAL
INTEGER_FEATURES = [f for f in NUMERIC if f != "adr"]

def clean(raw):
    df = raw.copy()

    df["children"] = df["children"].fillna(0)
    df["kids"] = (df["children"] + df["babies"]).astype(int)
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["is_repeated_guest"] = df["is_repeated_guest"].map({0: "no", 1: "yes"})

    df = df[FEATURES + [TARGET]].copy()
    df = df.drop_duplicates().reset_index(drop=True)

    df = df[df["adults"] > 0]
    df = df[df["total_nights"] > 0]
    df = df[(df["adr"] > 0) & (df["adr"] < 1000)]
    df = df[df["market_segment"] != "Undefined"]

    print('Final num of rows: ', len(df))

    for f in INTEGER_FEATURES:
        df[f] = df[f].astype(int)
    df["adr"] = df["adr"].astype(float)
    for f in CATEGORICAL:
        df[f] = df[f].astype(str)
    return df
