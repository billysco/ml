use burn::tensor::{backend::Backend, Tensor};

/// Contrastive loss for similarity learning
/// 
/// Given pairs of embeddings and similarity labels, compute the loss.
/// Similar pairs should have small distance, dissimilar pairs should have large distance.
pub fn contrastive_loss<B: Backend>(
    embeddings_a: Tensor<B, 2>,
    embeddings_b: Tensor<B, 2>,
    labels: Tensor<B, 1>,
    margin: f32,
) -> Tensor<B, 1> {
    // Compute Euclidean distance
    let diff = embeddings_a - embeddings_b;
    let distances = diff.clone().powf_scalar(2.0).sum_dim(1).sqrt();

    // labels: 1 for similar, 0 for dissimilar
    let similar_loss = labels.clone() * distances.clone().powf_scalar(2.0);
    let dissimilar_loss = (Tensor::ones_like(&labels) - labels)
        * (Tensor::full([distances.dims()[0]], margin, &distances.device()) - distances)
            .clamp_min(0.0)
            .powf_scalar(2.0);

    let loss = similar_loss + dissimilar_loss;
    loss.mean()
}

/// Cosine embedding loss for similarity learning
/// 
/// Uses cosine similarity instead of Euclidean distance.
/// labels: 1 for similar, -1 for dissimilar
pub fn cosine_embedding_loss<B: Backend>(
    embeddings_a: Tensor<B, 2>,
    embeddings_b: Tensor<B, 2>,
    labels: Tensor<B, 1>,
    margin: f32,
) -> Tensor<B, 1> {
    // Normalize embeddings
    let norm_a = embeddings_a.clone().powf_scalar(2.0).sum_dim(1).sqrt().unsqueeze_dim(1);
    let norm_b = embeddings_b.clone().powf_scalar(2.0).sum_dim(1).sqrt().unsqueeze_dim(1);

    let embeddings_a_norm = embeddings_a / (norm_a + 1e-8);
    let embeddings_b_norm = embeddings_b / (norm_b + 1e-8);

    // Cosine similarity
    let cosine_sim = (embeddings_a_norm * embeddings_b_norm).sum_dim(1);

    // Loss computation
    // For similar pairs (label=1): loss = 1 - cosine_sim
    // For dissimilar pairs (label=-1): loss = max(0, cosine_sim - margin)
    let similar_mask = (labels.clone() + 1.0) / 2.0; // Convert -1/1 to 0/1
    let dissimilar_mask = Tensor::ones_like(&similar_mask) - similar_mask.clone();

    let similar_loss = similar_mask * (Tensor::ones_like(&cosine_sim) - cosine_sim.clone());
    let dissimilar_loss = dissimilar_mask
        * (cosine_sim - Tensor::full([cosine_sim.dims()[0]], margin, &cosine_sim.device()))
            .clamp_min(0.0);

    let loss = similar_loss + dissimilar_loss;
    loss.mean()
}

/// Multiple negatives ranking loss (InfoNCE)
/// 
/// Used for sentence-transformer style training.
/// Given a batch of (anchor, positive) pairs, treats all other positives as negatives.
pub fn multiple_negatives_ranking_loss<B: Backend>(
    anchor_embeddings: Tensor<B, 2>,
    positive_embeddings: Tensor<B, 2>,
    temperature: f32,
) -> Tensor<B, 1> {
    let batch_size = anchor_embeddings.dims()[0];

    // Normalize embeddings
    let anchor_norm = l2_normalize(anchor_embeddings);
    let positive_norm = l2_normalize(positive_embeddings);

    // Compute similarity matrix: [batch_size, batch_size]
    let similarity_matrix = anchor_norm.matmul(positive_norm.transpose()) / temperature;

    // Labels are just the diagonal (each anchor matches its corresponding positive)
    let labels = Tensor::arange(0..batch_size as i64, &similarity_matrix.device());

    // Cross-entropy loss
    let log_softmax = burn::tensor::activation::log_softmax(similarity_matrix, 1);
    let loss = -log_softmax
        .gather(1, labels.unsqueeze_dim(1))
        .squeeze(1);

    loss.mean()
}

/// L2 normalization of embeddings
fn l2_normalize<B: Backend>(embeddings: Tensor<B, 2>) -> Tensor<B, 2> {
    let norms = embeddings
        .clone()
        .powf_scalar(2.0)
        .sum_dim(1)
        .sqrt()
        .unsqueeze_dim(1);
    embeddings / (norms + 1e-8)
}

/// Classification loss (cross-entropy)
/// 
/// For classification tasks where we add a classification head on top of embeddings.
pub fn classification_loss<B: Backend>(
    logits: Tensor<B, 2>,
    labels: Tensor<B, 1, burn::tensor::Int>,
) -> Tensor<B, 1> {
    let log_softmax = burn::tensor::activation::log_softmax(logits.clone(), 1);
    let num_classes = logits.dims()[1];

    // One-hot encode labels
    let one_hot = Tensor::zeros([labels.dims()[0], num_classes], &logits.device());
    let one_hot = one_hot.scatter(1, labels.unsqueeze_dim(1), Tensor::ones_like(&one_hot));

    // Cross-entropy
    let loss = -(log_softmax * one_hot).sum_dim(1);
    loss.mean()
}

/// Mean squared error loss
/// 
/// For regression tasks on embeddings.
pub fn mse_loss<B: Backend>(predictions: Tensor<B, 2>, targets: Tensor<B, 2>) -> Tensor<B, 1> {
    let diff = predictions - targets;
    let squared_diff = diff.powf_scalar(2.0);
    squared_diff.mean()
}

/// Triplet loss for metric learning
/// 
/// Given anchor, positive, and negative embeddings, ensure that
/// distance(anchor, positive) + margin < distance(anchor, negative)
pub fn triplet_loss<B: Backend>(
    anchor_embeddings: Tensor<B, 2>,
    positive_embeddings: Tensor<B, 2>,
    negative_embeddings: Tensor<B, 2>,
    margin: f32,
) -> Tensor<B, 1> {
    // Compute distances
    let pos_diff = anchor_embeddings.clone() - positive_embeddings;
    let neg_diff = anchor_embeddings - negative_embeddings;

    let pos_dist = pos_diff.powf_scalar(2.0).sum_dim(1);
    let neg_dist = neg_diff.powf_scalar(2.0).sum_dim(1);

    // Triplet loss: max(0, pos_dist - neg_dist + margin)
    let loss = (pos_dist - neg_dist + margin).clamp_min(0.0);
    loss.mean()
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray;

    #[test]
    fn test_contrastive_loss() {
        let device = Default::default();

        // Create sample embeddings
        let emb_a = Tensor::<TestBackend, 2>::from_floats([[1.0, 0.0], [0.0, 1.0]], &device);
        let emb_b = Tensor::<TestBackend, 2>::from_floats([[1.0, 0.1], [-1.0, 0.0]], &device);
        let labels = Tensor::<TestBackend, 1>::from_floats([1.0, 0.0], &device);

        let loss = contrastive_loss(emb_a, emb_b, labels, 1.0);
        assert!(loss.into_scalar() >= 0.0);
    }

    #[test]
    fn test_multiple_negatives_ranking_loss() {
        let device = Default::default();

        let anchors = Tensor::<TestBackend, 2>::from_floats(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            &device,
        );
        let positives = Tensor::<TestBackend, 2>::from_floats(
            [[1.0, 0.1], [0.1, 1.0], [1.0, 0.9]],
            &device,
        );

        let loss = multiple_negatives_ranking_loss(anchors, positives, 0.05);
        assert!(loss.into_scalar() >= 0.0);
    }
}

