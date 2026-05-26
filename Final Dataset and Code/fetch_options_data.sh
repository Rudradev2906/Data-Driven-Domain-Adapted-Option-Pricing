#!/bin/bash

# ==============================================================================
# NSE F&O Bhavcopy Annual Extraction Pipeline
# ==============================================================================

# 1. Define the temporal boundaries for the dataset
START_DATE="2015-01-01"
END_DATE="2020-04-30"

# 2. Define and initialize the target directory
DEST_DIR="./Dataset"
mkdir -p "$DEST_DIR"

# Initialize the tracking variable
CURRENT_DATE="$START_DATE"

echo "Initiating F&O Bhavcopy download from $START_DATE to $END_DATE..."
echo "Target Directory: $DEST_DIR"
echo "----------------------------------------------------------------------"

# 3. Iterative Retrieval Loop
while [[ "$CURRENT_DATE" < "$END_DATE" || "$CURRENT_DATE" == "$END_DATE" ]]; do
    
    # Extract the day of the week (1=Monday ... 7=Sunday) using GNU date
    DAY_OF_WEEK=$(date -d "$CURRENT_DATE" +%u)

    # 4. Market Microstructure Filter: Execute only on weekdays (Mon-Fri)
    if [ "$DAY_OF_WEEK" -le 5 ]; then
        echo "--> Fetching market data for: $CURRENT_DATE"
        
        # Execute the jugaad-data CLI command for the specific date
        jdata bhavcopy -d "$DEST_DIR" -f "$CURRENT_DATE" -t "$CURRENT_DATE" --fo
        
        # 5. Rate-Limiting Guardrail: Crucial for maintaining connection stability
        sleep 2
    else
        echo "--- Skipping weekend: $CURRENT_DATE"
    fi

    # 6. Step forward by one day
    CURRENT_DATE=$(date -d "$CURRENT_DATE + 1 day" +%Y-%m-%d)
    
done

echo "----------------------------------------------------------------------"
echo "Data extraction pipeline completed successfully."
