import configparser
from datetime import (datetime, timezone)
import logging
import numpy as np
import pandas as pd
import requests
import sys
import time

def main():
    # BitCraft is buggy, sometimes a buy and sell can be in the same clame, thus distance=0
    np.seterr(divide='ignore', invalid='ignore')

    t_start = datetime.now(timezone.utc)
    logging.info(f"Started at {t_start.strftime('%Y-%m-%d %H:%M %Z')}")

    logging.info("Loading config.ini file.")
    config = configparser.ConfigParser()
    config.read("config.ini")
    claim_url = config["Target"]["claim_url"]
    exports_only = config["Target"]["exports_only"]
    query_rate = float(config["API"]["query_rate"])

    logging.info("Initializing API client.")
    data_client = bitjita_client(query_rate)

    claim_id = claim_url.split("claims/")[1]
    logging.info("Querying Bitjita for info on specified claim.")
    primary_data = data_client._make_request(f"claims/{claim_id}").get("claim",{})
    primary_name = primary_data.get("name","Unknown")
    primary_region = primary_data.get("regionName","Unknown")
    X0 = primary_data.get("locationX",0)
    Z0 = primary_data.get("locationZ",0)
    logging.info(f"Targeted claim identified as: {primary_name} of the {primary_region} region.")

    logging.info("Querying local market.")
    query_str = "market?hasOrders=true"
    if exports_only == "True":
        query_str += "&hasSellOrders=true"
    query_str += f"&claimEntityId={claim_id}"
    item_list = data_client._make_request(query_str)
    item_list = item_list.get("data",{})
    item_list = item_list.get("items",[])
    total_N = len(item_list)
    logging.info(f"{total_N:,} items identified on the given market.")

    # Columns for first-pass trimmming of market data
    market_cols_0 = [
        "itemName",
        "itemTypeStr",
        "itemId",
        "itemType",
        "itemVolume",
        "priceThreshold",
        "quantity",
        "claimEntityId",
        "claimName",
        "regionName",
    ]

    logging.info("Beginning deeper analysis of each individual item on the market.")
    full_df = pd.DataFrame(data=None)
    for i in range(0,total_N):
        if i%10 == 0:
            logging.info(f"   {np.round(100*i/total_N,2)} % Complete: {i:,}/{total_N:,} Items")
        item = item_list[i]

        # Convert item type integer to string
        item_name = item.get("name","Unknown")
        item_type = item.get("itemType",-1)
        item_id = item.get("id",0)
        item_volume = item.get("volume",0)
        if item_type == 0:
            item_type_str = "item"
        elif item_type == 1:
            item_type_str = "cargo"
        else:
            # Skip items with unknown item types
            continue

        # Get data on all the trade orders worldwide for the given item
        try:
            item_market = data_client._make_request(f"market/{item_type_str}/{item_id}")
        except:
            logging.error(f"Unable to complete query for {item_type_str} id {item_id}, pausing queries.")
            time.sleep(10)
            logging.info("Continuing, skipping failed query.")
            continue
        item_stats = item_market.get("stats",{})
        # Skipping items that very obviously don't have a compatible market
        if (not item_stats["highestBuy"]) or (not item_stats["lowestSell"]):
            continue
        if item_stats["highestBuy"] <= item_stats["lowestSell"]:
            continue
        item_buys = item_market.get("buyOrders",[])
        item_sells = item_market.get("sellOrders",[])

        # Skip items where there is not a presence of both buy and sell orders
        # SHOULD be a redundant check
        if len(item_sells)==0 or len(item_buys)==0:
            continue

        # Convert market data list of dicts to pandas DataFrames
        all_buys = pd.DataFrame(item_buys)
        all_sells = pd.DataFrame(item_sells)

        # Optionally only consider sell orders at the specified claim
        if exports_only == "True":
            all_sells = all_sells[all_sells["claimEntityId"]==claim_id].reset_index(drop=True)
            if len(all_sells) == 0:
                continue

        # Add name and type fields
        all_buys["itemName"] = item_name
        all_sells["itemName"] = item_name
        all_buys["itemTypeStr"] = item_type_str.capitalize()
        all_sells["itemTypeStr"] = item_type_str.capitalize()
        all_buys["itemVolume"] = item_volume
        all_sells["itemVolume"] = item_volume

        # Trim market data to only the immediately relevant columns
        all_buys = all_buys[market_cols_0]
        all_sells = all_sells[market_cols_0]

        # Sum columns along quantity which are otherwise identical
        all_buys["quantity"] = all_buys["quantity"].astype(int)
        all_sells["quantity"] = all_sells["quantity"].astype(int)
        all_buys = all_buys.groupby(by=[x for x in market_cols_0 if x!="quantity"],as_index=False)["quantity"].sum()
        all_sells = all_sells.groupby(by=[x for x in market_cols_0 if x!="quantity"],as_index=False)["quantity"].sum()

        # Re-order columns again
        all_buys = all_buys[market_cols_0]
        all_sells = all_sells[market_cols_0]

        # Rename certain columns in preparation for merge
        buy_rename = {
            "priceThreshold":"Buying Price",
            "quantity":"Buying Quantity",
            "claimEntityId":"buyClaimEntityId",
            "claimName": "Buying Claim",
            "regionName": "Buying Region",
        }
        sell_rename = {
            "priceThreshold":"Selling Price",
            "quantity":"Selling Quantity",
            "claimEntityId":"sellClaimEntityId",
            "claimName": "Selling Claim",
            "regionName": "Selling Region",
        }
        all_buys = all_buys.rename(buy_rename,axis=1)
        all_sells = all_sells.rename(sell_rename,axis=1)

        # Perform the merge
        join_columns = [
            "itemName",
            "itemTypeStr",
            "itemId",
            "itemType",
            "itemVolume",
            ]

        merged_df = pd.merge(
            left=all_sells,
            right=all_buys,
            left_on = join_columns,
            right_on = join_columns,
            how="inner",
            )
        
        # Filter out trades that dont' start/end at the claim of interest
        merged_df = merged_df[(merged_df["sellClaimEntityId"]==claim_id) | (merged_df["buyClaimEntityId"]==claim_id)]

        # Calculate profitability
        merged_df["Buying Price"] = merged_df["Buying Price"].astype(int)
        merged_df["Selling Price"] = merged_df["Selling Price"].astype(int)
        merged_df["Trade Quantity"] = merged_df[["Buying Quantity","Selling Quantity"]].min(axis=1)
        merged_df["Unit Profit"] = merged_df["Buying Price"] - merged_df["Selling Price"]
        merged_df["Max Profit"] = merged_df["Unit Profit"]*merged_df["Trade Quantity"]

        # Filter out trades that are strictly unprofitable
        merged_df = merged_df[merged_df["Unit Profit"]>0]

        # Add to the main dataframe
        full_df = pd.concat([full_df,merged_df],ignore_index=True)
    logging.info("Unit profitability calculated and filtered.")

    logging.info("Beginning calculation of straight-line distances.")
    claim_list = pd.unique(full_df[["buyClaimEntityId","sellClaimEntityId"]].values.ravel("K"))
    claim_N = len(claim_list)
    logging.info(f"{claim_N:,} identified profitable trade partners.")
    try:
        loc_dict = {}
        loc_df = pd.read_csv("saved_claim_locations.csv", index_col=0)
        d = loc_df.to_dict("split")
        d = dict(zip(d["index"], d["data"]))
        for claim_id_iter in d:
            loc_dict[str(claim_id_iter)] = {"X":d[claim_id_iter][0],"Z":d[claim_id_iter][1]}
        logging.info("Succesfully loaded saved claim locations.")
    except:
        logging.warning("Unable to load saved claim locations.")
        loc_dict = {}

    dist_dict = {}
    for i in range(0,claim_N):
        if i%10 == 0:
            logging.info(f"   {np.round(100*i/claim_N,2)} % Complete: {i:,}/{claim_N:,} Claims")
        claim_id_iter = claim_list[i]
        if claim_id_iter not in loc_dict:
            logging.info(f"      Querying Bitjita for location of claim id {claim_id_iter}")
            try:
                claim = data_client._make_request(f"claims/{claim_id_iter}")["claim"]
            except:
                logging.error("      Query failed, skipping claim.")
                continue
            loc_dict[claim_id_iter] = {"X":claim["locationX"],"Z":claim["locationZ"]}

        # Calculating distance to primary claim
        claim_X = loc_dict[claim_id_iter]["X"]
        claim_Z = loc_dict[claim_id_iter]["Z"]

        dist = np.round(np.sqrt(((X0-claim_X)**2) + ((Z0-claim_Z)**2))/3,2)
        dist_dict[claim_id_iter] = dist

    logging.info("Saving claim locations to speed up future mapping.")
    loc_df = pd.DataFrame.from_dict(loc_dict,orient="index")
    loc_df.to_csv("saved_claim_locations.csv")
    
    logging.info("Applying calculated distances.")
    for i in range(0,len(full_df)):
        claim_0 = full_df.loc[i,"buyClaimEntityId"]
        claim_1 = full_df.loc[i,"sellClaimEntityId"]

        # Identifying the claim in the trade which is NOT the primary claim of interest
        if claim_0 == claim_id:
            target_claim = claim_1
        else:
            target_claim = claim_0
        
        full_df.loc[i,"Distance"] = dist_dict.get(target_claim,np.inf)
        full_df.loc[i,"Max Profit per 1k Dist"] = np.round(1000*full_df.iloc[i]["Max Profit"]/full_df.iloc[i]["Distance"],2)

    logging.info("Applying trade capacity limits.")
    player_capacity = {
        "item_slots": int(config["Player_Slots"]["item_slots"]),
        "cargo_slots": int(config["Player_Slots"]["cargo_slots"]),
        "item_slot_size": int(config["Player_Slots"]["item_slot_size"]),
        "cargo_slot_size": int(config["Player_Slots"]["cargo_slot_size"]),
        }
    vehicle_capacity = {
        "item_slots": int(config["Vehicle_Slots"]["item_slots"]),
        "cargo_slots": int(config["Vehicle_Slots"]["cargo_slots"]),
        "item_slot_size": int(config["Vehicle_Slots"]["item_slot_size"]),
        "cargo_slot_size": int(config["Vehicle_Slots"]["cargo_slot_size"]),
        }
    base_item_qty = player_capacity["item_slot_size"]*player_capacity["item_slots"]
    base_cargo_qty = player_capacity["cargo_slot_size"]*player_capacity["cargo_slots"]
    full_df["itemVolume"] = full_df["itemVolume"].astype(int)
    for i in range(0,len(full_df)):
        if full_df.loc[i,"itemTypeStr"] == "Item":
            qty = (vehicle_capacity["item_slot_size"]*vehicle_capacity["item_slots"])
            qty += base_item_qty
        elif full_df.loc[i,"itemTypeStr"] == "Cargo":
            qty = (vehicle_capacity["cargo_slot_size"]*vehicle_capacity["cargo_slots"])
            qty += base_cargo_qty
        else:
            qty = 0

        if full_df.iloc[i]["itemVolume"] == 0:
            qty = np.inf
        else:
            qty = int(qty/full_df.iloc[i]["itemVolume"])
        full_df.loc[i,"Carryable Quantity"] = int(min([full_df.iloc[i]["Trade Quantity"],qty]))

    full_df["Carryable Quantity"] = full_df["Carryable Quantity"].astype(int)
    full_df["Carryable Profit"] = full_df["Carryable Quantity"] * full_df["Unit Profit"]
    full_df["Carryable Profit per 1k Dist"] = np.round(1000*full_df["Carryable Profit"]/full_df["Distance"],2)

    # Deleting columns that are no longer necessary
    full_df = full_df.drop(["itemId","itemType","itemVolume","buyClaimEntityId","sellClaimEntityId"],axis=1)
    # Rename particular columns that still have API names
    full_df = full_df.rename({"itemName":"Item","itemTypeStr":"Item Type"},axis=1)

    # Sort DatFrame by maximum profitability
    full_df = full_df.sort_values("Max Profit per 1k Dist",ascending=False)

    t_end = datetime.now(timezone.utc)
    t_diff = int(np.round((t_end-t_start).seconds/60))
    logging.info(f"Analysis completed at {t_end.strftime('%Y-%m-%d %H:%M %Z')}, taking {t_diff} [min].")

    try:
        full_df.to_csv(f"output/BitNomad-{primary_name}.csv",index=False)
    except:
        full_df.to_csv(f"output/BitNomad-ERROR.csv",index=False)

class bitjita_client():
    """
    A client class for making queries to the Bitjita public API.
    """
    def __init__(self,query_rate):
        self.base_url = "https://bitjita.com/api"
        self.query_rate = query_rate

    def _make_request(self,endpoint,params=None):
        try:
            headers = {
                "User-Agent": "BitNomad [Narrowly Distributed] (Jadis)"
            }
            url = f"{self.base_url}/{endpoint}"
            response = requests.get(
                url=url,
                params=params,
            )
            response.raise_for_status()
            time.sleep(self.query_rate)
            return response.json()
        except requests.exceptions.RequestException as e:
            logging.error(f"Bitjita API Request failed: {e}")
            raise

if __name__ == "__main__":
    # Initialize logging to both console and log file
    logging.basicConfig(
        # level=logging.DEBUG,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("bc-gradient.log", mode="w"),
        ],
        force=True,
    )
    logging.info("===== BitNomad Starting =====")
    main()
    logging.info("=== BitNomad Shutting Down ===")
    logging.shutdown()