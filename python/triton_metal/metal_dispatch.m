/**
 * metal_dispatch — Native Obj-C CPython extension for Metal GPU dispatch.
 *
 * Eliminates PyObjC overhead (~0.3ms per call) by providing direct Metal API
 * access from Python via integer handles. All Metal objects (device, queue,
 * pipelines, buffers) are stored in C-level arrays and referenced by index.
 *
 * Build:
 *   clang -shared -o metal_dispatch.so metal_dispatch.m \
 *     -framework Metal -framework Foundation \
 *     $(python3-config --includes --ldflags) -undefined dynamic_lookup
 */

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <Python.h>

// ─── Global State ────────────────────────────────────────
static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;

// Object storage — indexed by integer handles
#define MAX_PIPELINES 256
#define MAX_BUFFERS 8192

static id<MTLComputePipelineState> g_pipelines[MAX_PIPELINES];
static int g_pipeline_count = 0;

static id<MTLBuffer> g_buffers[MAX_BUFFERS];
static int g_buffer_count = 0;

// Current command buffer/encoder for batched dispatch
static id<MTLCommandBuffer> g_cmd_buffer = nil;
static id<MTLComputeCommandEncoder> g_encoder = nil;
static int g_dispatch_count = 0;

// ─── init_device() ───────────────────────────────────────
static PyObject* md_init_device(PyObject* self, PyObject* args) {
    if (g_device != nil) {
        Py_RETURN_NONE;
    }

    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (g_device == nil) {
            PyErr_SetString(PyExc_RuntimeError, "No Metal device found");
            return NULL;
        }
        g_queue = [g_device newCommandQueue];
        if (g_queue == nil) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to create command queue");
            return NULL;
        }
    }
    Py_RETURN_NONE;
}

// ─── compile_kernel(msl_source, function_name) → pipeline_handle ─
static PyObject* md_compile_kernel(PyObject* self, PyObject* args) {
    const char* msl_source;
    const char* func_name;
    if (!PyArg_ParseTuple(args, "ss", &msl_source, &func_name))
        return NULL;

    if (g_device == nil) {
        PyErr_SetString(PyExc_RuntimeError, "Device not initialized. Call init_device() first.");
        return NULL;
    }
    if (g_pipeline_count >= MAX_PIPELINES) {
        PyErr_SetString(PyExc_RuntimeError, "Pipeline limit reached");
        return NULL;
    }

    @autoreleasepool {
        NSError* error = nil;
        NSString* source = [NSString stringWithUTF8String:msl_source];
        id<MTLLibrary> library = [g_device newLibraryWithSource:source options:nil error:&error];
        if (library == nil) {
            NSString* desc = [error localizedDescription];
            PyErr_Format(PyExc_RuntimeError, "Metal compilation failed: %s", [desc UTF8String]);
            return NULL;
        }

        NSString* name = [NSString stringWithUTF8String:func_name];
        id<MTLFunction> func = [library newFunctionWithName:name];
        if (func == nil) {
            PyErr_Format(PyExc_RuntimeError, "Function '%s' not found", func_name);
            return NULL;
        }

        id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:func error:&error];
        if (pipeline == nil) {
            NSString* desc = [error localizedDescription];
            PyErr_Format(PyExc_RuntimeError, "Pipeline creation failed: %s", [desc UTF8String]);
            return NULL;
        }

        int handle = g_pipeline_count;
        g_pipelines[handle] = pipeline;
        g_pipeline_count++;
        return PyLong_FromLong(handle);
    }
}

// ─── create_buffer(nbytes) → (handle, pointer_as_int) ───
static PyObject* md_create_buffer(PyObject* self, PyObject* args) {
    unsigned long nbytes;
    if (!PyArg_ParseTuple(args, "k", &nbytes))
        return NULL;

    if (g_device == nil) {
        PyErr_SetString(PyExc_RuntimeError, "Device not initialized");
        return NULL;
    }
    if (g_buffer_count >= MAX_BUFFERS) {
        PyErr_SetString(PyExc_RuntimeError, "Buffer limit reached");
        return NULL;
    }

    @autoreleasepool {
        id<MTLBuffer> buf = [g_device newBufferWithLength:nbytes
                                                  options:MTLResourceStorageModeShared];
        if (buf == nil) {
            PyErr_Format(PyExc_RuntimeError, "Failed to allocate %lu bytes", nbytes);
            return NULL;
        }

        int handle = g_buffer_count;
        g_buffers[handle] = buf;
        g_buffer_count++;

        // Return (handle, raw_pointer_as_int) for numpy wrapping
        uintptr_t ptr = (uintptr_t)[buf contents];
        return Py_BuildValue("(iK)", handle, (unsigned long long)ptr);
    }
}

// ─── create_buffer_from_data(data_bytes, nbytes) → (handle, pointer) ─
static PyObject* md_create_buffer_from_data(PyObject* self, PyObject* args) {
    Py_buffer data;
    unsigned long nbytes;
    if (!PyArg_ParseTuple(args, "y*k", &data, &nbytes))
        return NULL;

    if (g_device == nil) {
        PyBuffer_Release(&data);
        PyErr_SetString(PyExc_RuntimeError, "Device not initialized");
        return NULL;
    }
    if (g_buffer_count >= MAX_BUFFERS) {
        PyBuffer_Release(&data);
        PyErr_SetString(PyExc_RuntimeError, "Buffer limit reached");
        return NULL;
    }

    @autoreleasepool {
        id<MTLBuffer> buf = [g_device newBufferWithBytes:data.buf
                                                  length:nbytes
                                                 options:MTLResourceStorageModeShared];
        PyBuffer_Release(&data);

        if (buf == nil) {
            PyErr_Format(PyExc_RuntimeError, "Failed to create buffer with %lu bytes", nbytes);
            return NULL;
        }

        int handle = g_buffer_count;
        g_buffers[handle] = buf;
        g_buffer_count++;

        uintptr_t ptr = (uintptr_t)[buf contents];
        return Py_BuildValue("(iK)", handle, (unsigned long long)ptr);
    }
}

// ─── buffer_contents(handle) → pointer_as_int ────────────
static PyObject* md_buffer_contents(PyObject* self, PyObject* args) {
    int handle;
    if (!PyArg_ParseTuple(args, "i", &handle))
        return NULL;

    if (handle < 0 || handle >= g_buffer_count || g_buffers[handle] == nil) {
        PyErr_Format(PyExc_ValueError, "Invalid buffer handle: %d", handle);
        return NULL;
    }

    uintptr_t ptr = (uintptr_t)[g_buffers[handle] contents];
    return PyLong_FromUnsignedLongLong((unsigned long long)ptr);
}

// ─── buffer_length(handle) → nbytes ──────────────────────
static PyObject* md_buffer_length(PyObject* self, PyObject* args) {
    int handle;
    if (!PyArg_ParseTuple(args, "i", &handle))
        return NULL;

    if (handle < 0 || handle >= g_buffer_count || g_buffers[handle] == nil) {
        PyErr_Format(PyExc_ValueError, "Invalid buffer handle: %d", handle);
        return NULL;
    }

    NSUInteger len = [g_buffers[handle] length];
    return PyLong_FromUnsignedLongLong((unsigned long long)len);
}

// ─── dispatch(pipeline_handle, buffer_handles, scalar_bytes, grid, tg_size) ─
static PyObject* md_dispatch(PyObject* self, PyObject* args) {
    int pipeline_handle;
    PyObject* buffer_list;
    PyObject* scalar_list;
    unsigned int gx, gy, gz;
    unsigned int tx, ty, tz;

    if (!PyArg_ParseTuple(args, "iOO(III)(III)",
                          &pipeline_handle, &buffer_list, &scalar_list,
                          &gx, &gy, &gz, &tx, &ty, &tz))
        return NULL;

    if (pipeline_handle < 0 || pipeline_handle >= g_pipeline_count) {
        PyErr_Format(PyExc_ValueError, "Invalid pipeline handle: %d", pipeline_handle);
        return NULL;
    }

    // Create command buffer/encoder if not exists
    if (g_encoder == nil) {
        g_cmd_buffer = [g_queue commandBuffer];
        g_encoder = [g_cmd_buffer computeCommandEncoder];
    }

    [g_encoder setComputePipelineState:g_pipelines[pipeline_handle]];

    // Set buffer arguments
    Py_ssize_t n_buffers = PyList_Size(buffer_list);
    for (Py_ssize_t i = 0; i < n_buffers; i++) {
        PyObject* item = PyList_GetItem(buffer_list, i);
        int buf_handle = (int)PyLong_AsLong(item);
        if (buf_handle < 0 || buf_handle >= g_buffer_count) {
            PyErr_Format(PyExc_ValueError, "Invalid buffer handle at index %zd: %d", i, buf_handle);
            return NULL;
        }
        [g_encoder setBuffer:g_buffers[buf_handle] offset:0 atIndex:(NSUInteger)i];
    }

    // Set scalar arguments (as raw bytes)
    Py_ssize_t n_scalars = PyList_Size(scalar_list);
    NSUInteger scalar_offset = (NSUInteger)n_buffers;
    for (Py_ssize_t i = 0; i < n_scalars; i++) {
        PyObject* item = PyList_GetItem(scalar_list, i);
        Py_buffer buf;
        if (PyObject_GetBuffer(item, &buf, PyBUF_SIMPLE) != 0) {
            PyErr_SetString(PyExc_TypeError, "Scalar args must be bytes-like");
            return NULL;
        }
        [g_encoder setBytes:buf.buf length:buf.len atIndex:scalar_offset + (NSUInteger)i];
        PyBuffer_Release(&buf);
    }

    // Dispatch
    MTLSize grid = MTLSizeMake(gx, gy, gz);
    MTLSize tg_size = MTLSizeMake(tx, ty, tz);
    [g_encoder dispatchThreadgroups:grid threadsPerThreadgroup:tg_size];

    g_dispatch_count++;
    Py_RETURN_NONE;
}

// ─── synchronize() → dispatch_count ──────────────────────
static PyObject* md_synchronize(PyObject* self, PyObject* args) {
    if (g_encoder == nil) {
        return PyLong_FromLong(0);
    }

    [g_encoder endEncoding];
    [g_cmd_buffer commit];
    [g_cmd_buffer waitUntilCompleted];

    NSError* error = [g_cmd_buffer error];
    if (error != nil) {
        NSString* desc = [error localizedDescription];
        PyErr_Format(PyExc_RuntimeError, "Metal GPU error: %s", [desc UTF8String]);
        g_encoder = nil;
        g_cmd_buffer = nil;
        int count = g_dispatch_count;
        g_dispatch_count = 0;
        return NULL;
    }

    int count = g_dispatch_count;
    g_encoder = nil;
    g_cmd_buffer = nil;
    g_dispatch_count = 0;
    return PyLong_FromLong(count);
}

// ─── release_buffer(handle) ──────────────────────────────
static PyObject* md_release_buffer(PyObject* self, PyObject* args) {
    int handle;
    if (!PyArg_ParseTuple(args, "i", &handle))
        return NULL;

    if (handle >= 0 && handle < g_buffer_count && g_buffers[handle] != nil) {
        g_buffers[handle] = nil;
    }
    Py_RETURN_NONE;
}

// ─── device_name() → string ──────────────────────────────
static PyObject* md_device_name(PyObject* self, PyObject* args) {
    if (g_device == nil) {
        Py_RETURN_NONE;
    }
    return PyUnicode_FromString([[g_device name] UTF8String]);
}

// ─── Module definition ──────────────────────────────────
static PyMethodDef MetalDispatchMethods[] = {
    {"init_device",            md_init_device,            METH_NOARGS,  "Initialize Metal device and command queue"},
    {"compile_kernel",         md_compile_kernel,         METH_VARARGS, "Compile MSL source, return pipeline handle"},
    {"create_buffer",          md_create_buffer,          METH_VARARGS, "Allocate MTLBuffer, return (handle, pointer)"},
    {"create_buffer_from_data",md_create_buffer_from_data,METH_VARARGS, "Allocate MTLBuffer from data, return (handle, pointer)"},
    {"buffer_contents",        md_buffer_contents,        METH_VARARGS, "Get buffer raw pointer as integer"},
    {"buffer_length",          md_buffer_length,          METH_VARARGS, "Get buffer length in bytes"},
    {"dispatch",               md_dispatch,               METH_VARARGS, "Encode a compute dispatch (no sync)"},
    {"synchronize",            md_synchronize,            METH_NOARGS,  "Commit and wait for all dispatches"},
    {"release_buffer",         md_release_buffer,         METH_VARARGS, "Release a buffer handle"},
    {"device_name",            md_device_name,            METH_NOARGS,  "Get Metal device name"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef metalDispatchModule = {
    PyModuleDef_HEAD_INIT,
    "metal_dispatch",
    "Native Metal GPU dispatch — eliminates PyObjC overhead",
    -1,
    MetalDispatchMethods
};

PyMODINIT_FUNC PyInit_metal_dispatch(void) {
    return PyModule_Create(&metalDispatchModule);
}
