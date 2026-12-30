/*
 * The C interface of the engine: one model and one conversation at a time.
 *
 * Errors. A function that can fail returns NULL on success and a luci_error
 * otherwise. The caller owns the error and frees it with luci_error_free. After
 * an error the output of the function is NULL for a handle, and unchanged for a
 * number.
 *
 * Handles. luci_engine_open gives an engine, which the caller owns and frees
 * with luci_engine_free. luci_conversation_start gives a conversation, which the
 * caller owns and frees with luci_conversation_free. A conversation borrows its
 * engine: free every conversation before its engine. A handle is freed once and
 * not used afterwards. An engine and its conversations are used by one thread at
 * a time.
 */
#ifndef LUCI_C_API_LUCI_H
#define LUCI_C_API_LUCI_H

#include <stddef.h>
#include <stdint.h>

#if !defined(_WIN32)
#define LUCI_API __attribute__((visibility("default")))
#elif defined(LUCI_BUILD) /* set while libluci itself is compiled */
#define LUCI_API __declspec(dllexport)
#else
#define LUCI_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct luci_engine luci_engine;
typedef struct luci_conversation luci_conversation;
typedef struct luci_error luci_error;

/* The values of the `device` argument. */
static const int32_t LUCI_DEVICE_CPU = 0;
static const int32_t LUCI_DEVICE_GPU = 1;

/* The text of `error`, which lives as long as `error`. NULL for NULL. */
LUCI_API const char *luci_error_message(const luci_error *error);
/* Frees `error`. NULL is allowed. */
LUCI_API void luci_error_free(luci_error *error);

/*
 * Loads the GGUF model at `model_path` onto `device`. `max_ctx` is the number of
 * tokens the KV storage holds and `max_chunk` the most tokens of one chunk of a
 * prompt; both are at least 1. The engine may hold more than `max_ctx`.
 * K and V are stored as q8_0.
 */
LUCI_API luci_error *luci_engine_open(const char *model_path, int32_t max_ctx, int32_t max_chunk,
                                      int32_t device, luci_engine **engine);
/* Frees `engine`, after all its conversations. NULL is allowed. */
LUCI_API void luci_engine_free(luci_engine *engine);

/*
 * Starts a new conversation. It ends every earlier conversation of `engine`:
 * their prefill and decode are errors, but they still have to be freed.
 */
LUCI_API luci_error *luci_conversation_start(luci_engine *engine,
                                             luci_conversation **conversation);
/*
 * Takes the `count` tokens of a turn and writes the greedy token after the last
 * one to `next`. A refused token leaves the conversation as it was. After a
 * failed compute it cannot be continued: start a new one.
 */
LUCI_API luci_error *luci_conversation_prefill(luci_conversation *conversation,
                                               const int32_t *tokens, size_t count, int32_t *next);
/* Takes one token and writes the next greedy one to `next`. */
LUCI_API luci_error *luci_conversation_decode(luci_conversation *conversation, int32_t token,
                                              int32_t *next);
/* Writes the number of tokens taken to `position`. */
LUCI_API luci_error *luci_conversation_position(const luci_conversation *conversation,
                                                int64_t *position);
/* Frees `conversation`. NULL is allowed. */
LUCI_API void luci_conversation_free(luci_conversation *conversation);

#ifdef __cplusplus
}
#endif

#endif /* LUCI_C_API_LUCI_H */
