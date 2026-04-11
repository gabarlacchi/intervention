import torch
import torch.nn as nn

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.init import xavier_normal_initialization
from recbole.model.loss import BPRLoss
from recbole.utils import InputType

class ItemKNN(GeneralRecommender):
    '''
        Computes item-item similarity matrix and makes recommendations
        based on weighted sum of similar items in user history

        Recbole implementation seems to be the gold standard (more efficient)
    '''

    input_type = InputType.POINTWISE

    

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        
        # Hyperparameters
        self.k = config["k"]  # number of neighbors
        self.shrinkage = config["shrinkage"]  # shrinkage term for similarity
        self.normalize = config.get("normalize", True)

        self.interaction_matrix = dataset.inter_matrix(form="csr").astype(float)
        
        # Compute item-item similarity matrix
        self.item_similarity_matrix = None
        self._compute_similarity()

        hist_items, _, hist_len = dataset.history_item_matrix()
        self.register_buffer("hist_items", hist_items)
        self.register_buffer("hist_len", hist_len)




class AdaptiveItemKNN_BPR(GeneralRecommender):
    '''
        Custom implementation of Item KNN in which the similarity 
        matrix C is treated as model parametrs and learned

        It comes from BPR paper
    '''
    # This way recbole provides user, positive item i, negative item j
    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        # Hyperparameters
        self.embedding_size = config["embedding_size"]
        self.reg_weight = config["reg_weight"]

        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size, padding_idx=0)

        self.loss = BPRLoss()

        self.apply(xavier_normal_initialization) # How to init the model

        hist_items, _, hist_len = dataset.history_item_matrix()

        # Save in cache of recbole
        self.register_buffer("hist_items", hist_items)  # [n_users, L]
        self.register_buffer("hist_len", hist_len)
    
    def _user_profile(self, user_ids):
        """
            Compute x_hat_ui: sum_{l in user history} e_l

            Returns: [batch, embedding_size]
        """
        # History of each user
        items = self.hist_items[user_ids]
        pad_mask = items.eq(0)
        hist_e = self.item_embedding(items)
        # There's a pad in recbole
        hist_e = hist_e.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        prof = hist_e.sum(dim=1)
        return prof
    
    def _score(self, user_ids, item_ids):
        prof = self._user_profile(user_ids)  # [B, D]
        item_e = self.item_embedding(item_ids)  # [B, D]
        # D is the embedding dimension
        
        # Dot product
        return torch.mul(prof, item_e).sum(dim=1)
    
    def calculate_loss(self, interaction):
        """
        BPR Loss: -ln σ(x_ui - x_uj) + λ||Θ||²
        Is within recbole so just call the function (General Recommender)
        """
        user = interaction[self.USER_ID]
        pos_item = interaction[self.ITEM_ID]
        neg_item = interaction[self.NEG_ITEM_ID]

        pos_score = self._score(user, pos_item)
        neg_score = self._score(user, neg_item)

        loss = self.loss(pos_score, neg_score)

        # L2 regularization
        if self.reg_weight > 0:
            reg = self.item_embedding.weight[1:].norm(p=2).pow(2)  # exclude padding
            loss = loss + self.reg_weight * reg

        return loss
    
    def predict(self, interaction):
        # Single prediction
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        return self._score(user, item)
    
    def full_sort_predict(self, interaction):
        # Preidict scores for all items for a given user
        # There's the batch so allow multiple scores predictions

        user = interaction[self.USER_ID]  # [B]
        prof = self._user_profile(user)  # [B, D]

        all_item_e = self.item_embedding.weight # [n_items, D]

        scores = torch.matmul(prof, all_item_e.transpose(0, 1))

        return scores.view(-1)