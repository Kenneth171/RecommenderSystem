import pandas as pd
import numpy as np

class CaseBaseManager:
    """
    Handles updating the Case Base during a recommendation session.
    As per McGinty's algorithm: CB = CB - R
    """
    @staticmethod
    def remove_recommendations(case_base_df: pd.DataFrame, recommendations_df: pd.DataFrame) -> pd.DataFrame:
        """Removes the displayed items from the case base so they aren't recommended again."""
        return case_base_df.drop(index=recommendations_df.index)


class SimulatedUser:
    def __init__(self, target_dict: dict, user_sim_model, id_col: str = None):
        self.target_dict = target_dict
        self.user_sim = user_sim_model
        self.id_col = id_col

        if self.id_col and self.id_col in self.target_dict:
            self.target_id = self.target_dict[self.id_col]
        else:
            self.target_id = None

    def is_target_found(self, recommendations_df: pd.DataFrame, target_index=None) -> bool:
        if target_index is not None:
            return target_index in recommendations_df.index
        if self.id_col and self.id_col in recommendations_df.columns:
            return self.target_id in recommendations_df[self.id_col].values
        return False

    def choose_preference(self, recommendations_df: pd.DataFrame, row_pos=None):
        """
        Vectorised user choice.
        If row_pos is provided, it MUST be the positional indices (0..N-1)
        of these recommendations in the SAME master df used to build user_sim_model.
        """
        if len(recommendations_df) == 0:
            return None

        # FAST PATH: use vectorised scoring if possible and row_pos provided
        if row_pos is not None and hasattr(self.user_sim, "sim_rows_to_target"):
            row_pos = np.asarray(row_pos, dtype=int)
            sims = self.user_sim.sim_rows_to_target(self.target_dict, row_idx=row_pos)
            best_local = int(np.argmax(sims))
            return recommendations_df.index[best_local]  # return df index label (as before)

        # fallback 
        best_sim = -1.0
        preferred_idx = None
        for idx, row in recommendations_df.iterrows():
            rec_dict = row.to_dict()
            sim_to_target = self.user_sim.sim_case_to_target(rec_dict, self.target_dict)
            if sim_to_target > best_sim:
                best_sim = sim_to_target
                preferred_idx = idx
        return preferred_idx


class InteractiveUser:
    """
    A manual terminal-based user for debugging and live demonstrations.
    Allows you to play the role of the user.
    """
    def __init__(self, display_cols: list):
        self.display_cols = display_cols

    def choose_preference(self, recommendations_df: pd.DataFrame):
        """Displays cases to the terminal and asks the human to pick one."""
        print("\n--- Recommended Cars ---")
        
        # Display options with 1-based indexing for the human
        display_df = recommendations_df[self.display_cols].copy()
        display_df.index = range(1, len(display_df) + 1)
        print(display_df.to_string())

        while True:
            choice = input(f"\nPick your preferred option (1-{len(display_df)}): ").strip()
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(display_df):
                    # Map the human's choice back to the actual DataFrame index
                    actual_index = recommendations_df.index[idx]
                    return actual_index
            print("Invalid choice. Try again.")

    def is_target_found(self) -> bool:
        """Asks the human if they want to stop searching."""
        ans = input("Is your ideal car in this list? (y/n): ").strip().lower()
        return ans.startswith("y")