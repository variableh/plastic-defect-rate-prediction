import json

with open('notebook.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Fix cell 23 (index 23) - replace confirmed_features with all_candidate_features
cell_idx = 23
new_source = [
    "\n",
    "# Create a working copy of the modeling dataset\n",
    "model_df_clean = model_df.copy()\n",
    "\n",
    "# Clean column names\n",
    "model_df_clean.columns = model_df_clean.columns.str.strip()\n",
    "\n",
    "# Sort orders chronologically\n",
    "model_df_clean = model_df_clean.sort_values(\n",
    "    by=\"record_date\"\n",
    ").reset_index(drop=True)\n",
    "\n",
    "# Validate the modeling dataset\n",
    "print(\"Dataset shape:\", model_df_clean.shape)\n",
    "print(\"Missing values:\", model_df_clean.isnull().sum().sum())\n",
    "print(\"Duplicate rows:\", model_df_clean.duplicated().sum())\n",
    "\n",
    "print(\"\\nDate range:\")\n",
    "print(model_df_clean[\"record_date\"].min())\n",
    "print(model_df_clean[\"record_date\"].max())\n",
    "\n",
    "print(\"\\nTarget statistics:\")\n",
    "print(model_df_clean[\"rejection_rate\"].describe())\n"
]

nb['cells'][cell_idx]['source'] = new_source

with open('notebook.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print('Cell 23 updated successfully')