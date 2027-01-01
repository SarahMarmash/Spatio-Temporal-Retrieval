

import math

def precision_at_k(relevance, k=10):

        # Get top k results
        top_results = relevance[:k]

        # Count relevant documents
        count = sum(r > 0 for r in top_results)

        # Calculate precision
        return count / k



def average_precision(relevance, total_relevant):

    # Initialize relevant count
    relevant_count=0
    precision_sum=0

    # Loop through relevance with rank
    for rank, grade in enumerate(relevance, start=1):
        # If document is relevant
        if grade > 0:
            # Increment relevant count
            relevant_count += 1
            # Add precision at current rank
            precision_sum += relevant_count / rank
    # Divide by total relevant documents
    return precision_sum / total_relevant if total_relevant else 0




import math

def dcg_at_k(relevance, k=10):
    score = 0

    for rank, grade in enumerate(relevance[:k], start=1):
        gain = 2 ** grade - 1
        discount = math.log2(rank + 1)

        score += gain / discount

    return score

def ndcg_at_k(relevance, all_relevance, k=10):
    # Calculate actual DCG
    dcg = dcg_at_k(relevance, k)

    # Get ideal ranking
    ideal = sorted(all_relevance, reverse=True)

    # Calculate ideal DCG
    idcg = dcg_at_k(ideal, k)

    # Normalize score
    return dcg / idcg if idcg else 0

def mean_average_precision(ap_scores):
    return sum(ap_scores) / len(ap_scores) if ap_scores else 0

    # Handle empty list
if __name__ == "__main__":
    print("Precision@5:", precision_at_k([2, 0, 1, 2, 0], 5))
    print("AP:", average_precision([2, 0, 1, 2], 3))
    print("nDCG@3:", ndcg_at_k([0, 2, 1], [2, 1, 0], 3))
    print("MAP:", mean_average_precision([0.6, 0.8, 1.0]))