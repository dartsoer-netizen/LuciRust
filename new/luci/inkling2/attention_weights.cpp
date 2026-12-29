#include <luci/inkling2/attention_weights.h>

namespace luci::inkling2 {
namespace {

// The rows of a joined product [rows, T], taken one part after the other.
class Rows {
public:
    explicit Rows(const Tensor & product) : product_(product) {}

    Tensor next(std::int64_t count) {
        const std::int64_t tokens = product_.shape().size(Axis::y);
        const Tensor part =
            product_.view(Shape(count, tokens), product_.stride(Axis::y),
                          static_cast<std::size_t>(taken_) * product_.stride(Axis::x));
        taken_ += count;
        return part;
    }
    // Q, gate, relative features and sink, which lead every joined product.
    QueryProjection queries(const Config & config) {
        const std::int64_t heads = config.size(Size::heads);
        const std::int64_t q = heads * config.size(Size::head_width);
        const Tensor query = next(q);
        const Tensor gate = next(q);
        const Tensor relative = next(heads * config.size(Size::relative_width));
        const Tensor sink = next(heads);
        return QueryProjection(query, gate, relative, sink);
    }

    // K or V.
    Tensor keys(const Config & config) {
        return next(config.size(Size::key_value_heads) * config.size(Size::head_width));
    }

private:
    Tensor product_;
    std::int64_t taken_ = 0;
};

}  // namespace

AttentionProjection AllJoined::project(TargetStep & step, const Tensor & x) const {
    Rows rows(step.use(all_).mul_mat(x));
    const QueryProjection queries = rows.queries(step.config());
    const Tensor k = rows.keys(step.config());
    const Tensor v = rows.keys(step.config());
    return AttentionProjection(queries, PlainKeys(k, v));
}

QueryProjection QueriesJoined::project(TargetStep & step, const Tensor & x) const {
    return Rows(step.use(queries_).mul_mat(x)).queries(step.config());
}

QueryProjection SeparateQueries::project(TargetStep & step, const Tensor & x) const {
    const Tensor q = step.use(q_).mul_mat(x);
    const Tensor gate = step.use(gate_).mul_mat(x);
    const Tensor relative = step.use(relative_).mul_mat(x);
    const Tensor sink = step.use(sink_).mul_mat(x);
    return QueryProjection(q, gate, relative, sink);
}

TappedKeys SeparateTaps::project(TargetStep & step, const AttentionInput & input) const {
    const Tensor k = step.use(k_).mul_mat(input.k());
    const Tensor v = step.use(v_).mul_mat(input.v());
    const Tensor k_taps = step.use(k_taps_).mul_mat(input.k());
    const Tensor v_taps = step.use(v_taps_).mul_mat(input.v());
    return TappedKeys(k, v, k_taps, v_taps);
}

PlainKeys SlidingKeys::project(TargetStep & step, const AttentionInput & input) const {
    return PlainKeys(step.use(k_).mul_mat(input.k()), step.use(v_).mul_mat(input.v()));
}

TappedKeys JoinedTaps::project(TargetStep & step, const AttentionInput & input) const {
    const std::int64_t taps =
        step.config().size(Size::taps) * step.config().size(Size::key_value_heads);
    Rows k_rows(step.use(k_).mul_mat(input.k()));
    const Tensor k = k_rows.keys(step.config());
    const Tensor k_taps = k_rows.next(taps);
    Rows v_rows(step.use(v_).mul_mat(input.v()));
    const Tensor v = v_rows.keys(step.config());
    const Tensor v_taps = v_rows.next(taps);
    return TappedKeys(k, v, k_taps, v_taps);
}

}  // namespace luci::inkling2
