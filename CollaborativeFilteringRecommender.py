import numpy as np
import json
import os

class ALSRecommender:
    """
    ALS Recommender system that loads a pre-trained npz model,
    providing recommendation and preference query functionalities.
    """
    def __init__(self, model_path):
        """
        Initialize and load the model
        
        Parameters:
            model_path (str): Path to the pre-trained npz model file
        """
        self.model_path = model_path
        self.X = None   # User latent factor matrix
        self.Y = None   # Item latent factor matrix
        self.user_map = None   # UserID -> index mapping
        self.item_map = None   # ItemID -> index mapping
        self.user_map_inv = None
        self.item_map_inv = None
        
        self._load_model()

    def _load_model(self):
        """
        Private method to load model data from npz file
        """
        if not os.path.exists(self.model_path):
            print(f"Error: Model file does not exist, please check the path '{self.model_path}'")
            return
        
        print(f"Loading ALS model from '{self.model_path}'...")
        data = np.load(self.model_path, allow_pickle=True)
        self.X = data['X']
        self.Y = data['Y']
        
        # json.loads requires string format, so convert to str before deserializing
        self.user_map = json.loads(str(data['user_map']))
        self.item_map = json.loads(str(data['item_map']))
        
        # Invert mappings for index -> original ID lookup
        self.user_map_inv = {v: k for k, v in self.user_map.items()}
        self.item_map_inv = {v: k for k, v in self.item_map.items()}
        
        print(f"Successfully loaded model data for {len(self.user_map)} users and {len(self.item_map)} items.")

    def recommend_for_user(self, user_id, k=15):
        """
        Recommendation interface
        
        Parameters:
            user_id: Original user ID (string)
            k: Number of recommendations
            
        Returns:
            dict {app_id: preference_score}
        """
        if self.X is None or self.Y is None:
            print("Model not loaded yet, cannot recommend.")
            return {}
        
        user_id = str(user_id)
        if user_id not in self.user_map:
            print(f"User {user_id} does not exist or is a cold start user")
            return {}
        
        user_idx = self.user_map[user_id]
        user_vec = self.X[user_idx]
        
        scores = user_vec @ self.Y.T
        top_idx = np.argsort(scores)[::-1][:k]
        
        result = {}
        for idx in top_idx:
            app_id = self.item_map_inv.get(int(idx))
            if app_id is not None:
                result[app_id] = float(scores[idx])
        return result

    def preference_query(self, user_id, app_id):
        """
        Query preference score of a user for a specific item
        
        Parameters:
            user_id: User ID (string)
            app_id: Item ID (string)
        
        Returns:
            preference_score (float)
        """
        if self.X is None or self.Y is None:
            print("Model not loaded yet, cannot query preference score.")
            return 0.0
        
        user_id = str(user_id)
        app_id = str(app_id)
        if user_id not in self.user_map or app_id not in self.item_map:
            return 0.0
        
        u_idx = self.user_map[user_id]
        i_idx = self.item_map[app_id]
        
        score = self.X[u_idx] @ self.Y[i_idx]
        return float(score)


def main():
    model_file = "/content/drive/My Drive/Colab Notebooks/implicit_als_model.npz"
    recommender = ALSRecommender(model_file)
    
    user = "14175765"
    k = 15
    print(f"Recommend {k} items for user {user}:")
    recs = recommender.recommend_for_user(user, k)
    for i, (app_id, score) in enumerate(sorted(recs.items(), key=lambda x: x[1], reverse=True), 1):
        print(f"{i}. Item ID: {app_id}, Preference Score: {score:.4f}")
    
    app = "219740"
    pref = recommender.preference_query(user, app)
    print(f"\nPreference score of user {user} for item {app}: {pref:.4f}")


if __name__ == "__main__":
    main()
