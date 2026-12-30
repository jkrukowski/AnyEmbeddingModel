#if canImport(Accelerate)
    import Accelerate
#endif

/// Operations that every engine uses on its inputs and outputs.
enum Vectors {
    /// Throws ``EmbeddingError/Kind/emptyText``
    /// for the first text that contains only whitespace.
    static func validate(_ texts: [String]) throws(EmbeddingError) {
        for (index, text) in texts.enumerated()
        where text.allSatisfy({ $0.isWhitespace || $0.isNewline }) {
            throw .emptyText(index: index)
        }
    }

    /// Returns `vector` scaled to unit length.
    ///
    /// - Throws: ``EmbeddingError/Kind/dimensionMismatch``
    ///   if the vector doesn't have `dimension` elements,
    ///   or ``EmbeddingError/Kind/invalidVector``
    ///   if it has zero length or a value that isn't finite.
    static func normalized(
        _ vector: [Float],
        dimension: Int,
        index: Int
    ) throws(EmbeddingError) -> [Float] {
        guard vector.count == dimension else {
            throw .dimensionMismatch(expected: dimension, actual: vector.count)
        }
        guard !vector.isEmpty else {
            throw .invalidVector(index: index)
        }
        #if canImport(Accelerate)
            let sum = vDSP.sumOfSquares(vector)
            // Subnormal squares can lose precision even when their sum is normal.
            // Use Double if the mean square is below the normal Float range.
            if sum.isFinite, sum >= Float(vector.count) * .leastNormalMagnitude {
                return vDSP.multiply(1 / sum.squareRoot(), vector)
            }
        #endif
        return try normalizedInDouble(vector, index: index)
    }

    /// Use Double when Float risks overflow or underflow, or when Accelerate is unavailable.
    private static func normalizedInDouble(
        _ vector: [Float],
        index: Int
    ) throws(EmbeddingError) -> [Float] {
        var squares = SIMD4<Double>.zero
        var i = 0
        while i <= vector.count - 4 {
            let values = SIMD4<Double>(
                Double(vector[i]),
                Double(vector[i + 1]),
                Double(vector[i + 2]),
                Double(vector[i + 3])
            )
            squares += values * values
            i += 4
        }
        var sum = squares.sum()
        while i < vector.count {
            let value = Double(vector[i])
            sum += value * value
            i += 1
        }
        let length = sum.squareRoot()
        if !length.isNormal {
            throw .invalidVector(index: index)
        }
        let scale = 1 / length
        return [Float](unsafeUninitializedCapacity: vector.count) { buffer, initializedCount in
            for i in vector.indices {
                buffer.initializeElement(at: i, to: Float(Double(vector[i]) * scale))
            }
            initializedCount = vector.count
        }
    }

    /// Returns each vector scaled to unit length,
    /// after a check that there is one vector for each text.
    ///
    /// - Parameter firstIndex: The index of the first vector in the caller's whole input,
    ///   for errors about a vector in a batch that is part of a larger input.
    static func normalized(
        _ vectors: [[Float]],
        count: Int,
        dimension: Int,
        firstIndex: Int = 0
    ) throws(EmbeddingError) -> [[Float]] {
        guard vectors.count == count else {
            throw .wrongVectorCount(expected: count, actual: vectors.count)
        }
        var result: [[Float]] = []
        result.reserveCapacity(vectors.count)
        for (index, vector) in vectors.enumerated() {
            result.append(try normalized(vector, dimension: dimension, index: firstIndex + index))
        }
        return result
    }

    /// Returns `tokens` with at most `limit` tokens.
    ///
    /// The last token stays, because the tokenizer puts a special token there:
    /// a separator for BERT, and `<|endoftext|>` for Qwen3, whose pooling reads it.
    /// That token can differ from the tokenizer's end-of-sequence token,
    /// so this function never adds one.
    static func truncated<Token>(_ tokens: [Token], limit: Int) -> [Token] {
        guard tokens.count > limit, let last = tokens.last else { return tokens }
        return Array(tokens.prefix(limit - 1)) + [last]
    }

    /// Splits `elements` into consecutive groups of at most `size` elements.
    static func batches<T>(_ elements: [T], size: Int) -> [ArraySlice<T>] {
        precondition(size > 0, "The batch size must be greater than zero.")
        return stride(from: 0, to: elements.count, by: size).map {
            elements[$0 ..< min($0 + size, elements.count)]
        }
    }
}
