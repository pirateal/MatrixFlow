package main

import (
	"context"
	"crypto/rand"
	"flag"
	"fmt"
	"log"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	libp2p "github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/core/peer"
	relayv2 "github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/relay"
	ma "github.com/multiformats/go-multiaddr"
)

type peerACL struct {
	allowAll bool
	allowed  map[peer.ID]struct{}
}

func (a *peerACL) contains(id peer.ID) bool {
	if a.allowAll {
		return true
	}
	_, ok := a.allowed[id]
	return ok
}

func (a *peerACL) AllowReserve(id peer.ID, _ ma.Multiaddr) bool {
	return a.contains(id)
}

func (a *peerACL) AllowConnect(src peer.ID, _ ma.Multiaddr, dest peer.ID) bool {
	return a.contains(src) && a.contains(dest)
}

func parsePeerACL(raw string) (*peerACL, error) {
	acl := &peerACL{allowed: make(map[peer.ID]struct{})}
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, fmt.Errorf("peer allow-list is required; pass explicit peer IDs or use '*' only for an intentionally public relay")
	}
	if raw == "*" {
		acl.allowAll = true
		return acl, nil
	}
	for _, item := range strings.Split(raw, ",") {
		value := strings.TrimSpace(item)
		if value == "" {
			continue
		}
		id, err := peer.Decode(value)
		if err != nil {
			return nil, fmt.Errorf("invalid peer ID %q: %w", value, err)
		}
		acl.allowed[id] = struct{}{}
	}
	if len(acl.allowed) == 0 {
		return nil, fmt.Errorf("peer allow-list was supplied but contained no peer IDs")
	}
	return acl, nil
}

func loadOrCreateIdentity(path string) (crypto.PrivKey, error) {
	raw, err := os.ReadFile(path)
	if err == nil {
		key, decodeErr := crypto.UnmarshalPrivateKey(raw)
		if decodeErr != nil {
			return nil, fmt.Errorf("decode identity key %q: %w", path, decodeErr)
		}
		return key, nil
	}
	if !os.IsNotExist(err) {
		return nil, fmt.Errorf("read identity key %q: %w", path, err)
	}

	key, _, err := crypto.GenerateEd25519Key(rand.Reader)
	if err != nil {
		return nil, fmt.Errorf("generate relay identity: %w", err)
	}
	encoded, err := crypto.MarshalPrivateKey(key)
	if err != nil {
		return nil, fmt.Errorf("marshal relay identity: %w", err)
	}
	if dir := filepath.Dir(path); dir != "." {
		if err := os.MkdirAll(dir, 0700); err != nil {
			return nil, fmt.Errorf("create identity directory: %w", err)
		}
	}
	if err := os.WriteFile(path, encoded, 0600); err != nil {
		return nil, fmt.Errorf("save identity key %q: %w", path, err)
	}
	return key, nil
}

func publicAddressFactory(publicIP string, tcpPort, quicPort int) (func([]ma.Multiaddr) []ma.Multiaddr, error) {
	ip := net.ParseIP(publicIP)
	if ip == nil || ip.To4() == nil || !ip.IsGlobalUnicast() || ip.IsPrivate() || ip.IsLoopback() {
		return nil, fmt.Errorf("public-ip must be a globally routable IPv4 address, got %q", publicIP)
	}

	tcpAddr, err := ma.NewMultiaddr(fmt.Sprintf("/ip4/%s/tcp/%d", publicIP, tcpPort))
	if err != nil {
		return nil, fmt.Errorf("build public TCP multiaddress: %w", err)
	}
	quicAddr, err := ma.NewMultiaddr(fmt.Sprintf("/ip4/%s/udp/%d/quic-v1", publicIP, quicPort))
	if err != nil {
		return nil, fmt.Errorf("build public QUIC multiaddress: %w", err)
	}

	return func(addrs []ma.Multiaddr) []ma.Multiaddr {
		out := make([]ma.Multiaddr, 0, len(addrs)+2)
		seen := make(map[string]struct{}, len(addrs)+2)
		for _, addr := range addrs {
			value := addr.String()
			if strings.Contains(value, "/ip4/0.0.0.0/") || strings.Contains(value, "/ip6/::/") {
				continue
			}
			if _, exists := seen[value]; exists {
				continue
			}
			seen[value] = struct{}{}
			out = append(out, addr)
		}
		for _, addr := range []ma.Multiaddr{tcpAddr, quicAddr} {
			value := addr.String()
			if _, exists := seen[value]; !exists {
				seen[value] = struct{}{}
				out = append(out, addr)
			}
		}
		return out
	}, nil
}

func buildRelayResources(maxDataMiB int64, maxDuration time.Duration, maxCircuits, bufferBytes int) (relayv2.Resources, error) {
	if maxDataMiB < 1 || maxDataMiB > 4096 {
		return relayv2.Resources{}, fmt.Errorf("max-data-mib must be between 1 and 4096")
	}
	if maxDuration <= 0 {
		return relayv2.Resources{}, fmt.Errorf("max-duration must be positive")
	}
	if maxCircuits < 1 || bufferBytes < 1024 {
		return relayv2.Resources{}, fmt.Errorf("max-circuits must be positive and buffer-bytes must be at least 1024")
	}

	resources := relayv2.DefaultResources()
	resources.Limit = &relayv2.RelayLimit{
		Duration: maxDuration,
		Data:     maxDataMiB * 1024 * 1024,
	}
	resources.MaxCircuits = maxCircuits
	resources.BufferSize = bufferBytes
	return resources, nil
}

func main() {
	tcpPort := flag.Int("tcp-port", 4001, "public TCP listen/forward port")
	quicPort := flag.Int("quic-port", 4001, "public UDP QUIC listen/forward port")
	publicIP := flag.String("public-ip", os.Getenv("MATRIXFLOW_RELAY_PUBLIC_IP"), "public IPv4 address to advertise")
	identityPath := flag.String("identity", "matrixflow-relay-key.bin", "persistent private identity key file")
	maxDataMiB := flag.Int64("max-data-mib", 256, "maximum relayed bytes per direction per circuit, in MiB")
	maxDuration := flag.Duration("max-duration", 45*time.Minute, "maximum lifetime of one relay circuit")
	maxCircuits := flag.Int("max-circuits", 16, "maximum concurrent circuits per peer")
	bufferBytes := flag.Int("buffer-bytes", 32*1024, "relay copy buffer size")
	allowPeers := flag.String("allow-peers", os.Getenv("MATRIXFLOW_RELAY_ALLOW_PEERS"), "comma-separated peer ID allow-list; '*' explicitly allows all peers")
	forcePublic := flag.Bool("force-public", false, "advertise relay service as public; enable only after port forwarding is configured")
	flag.Parse()

	if *tcpPort < 1 || *tcpPort > 65535 || *quicPort < 1 || *quicPort > 65535 {
		log.Fatal("ports must be between 1 and 65535")
	}
	resources, err := buildRelayResources(*maxDataMiB, *maxDuration, *maxCircuits, *bufferBytes)
	if err != nil {
		log.Fatal(err)
	}

	acl, err := parsePeerACL(*allowPeers)
	if err != nil {
		log.Fatal(err)
	}
	identity, err := loadOrCreateIdentity(*identityPath)
	if err != nil {
		log.Fatal(err)
	}


	options := []libp2p.Option{
		libp2p.ListenAddrStrings(
			fmt.Sprintf("/ip4/0.0.0.0/tcp/%d", *tcpPort),
			fmt.Sprintf("/ip4/0.0.0.0/udp/%d/quic-v1", *quicPort),
		),
		libp2p.Identity(identity),
		libp2p.EnableRelayService(relayv2.WithResources(resources), relayv2.WithACL(acl)),
		libp2p.EnableHolePunching(),
	}

	if *forcePublic {
		options = append(options, libp2p.ForceReachabilityPublic())
	}
	if strings.TrimSpace(*publicIP) != "" {
		factory, err := publicAddressFactory(*publicIP, *tcpPort, *quicPort)
		if err != nil {
			log.Fatal(err)
		}
		options = append(options, libp2p.AddrsFactory(factory))
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	node, err := libp2p.New(options...)
	if err != nil {
		log.Fatalf("start libp2p relay node: %v", err)
	}
	defer func() {
		if err := node.Close(); err != nil {
			log.Printf("close relay node: %v", err)
		}
	}()

	log.Println("MATRIXFLOW_RELAY_SERVER=ACTIVE")
	log.Printf("MATRIXFLOW_RELAY_PEER_ID=%s", node.ID())
	log.Printf("MATRIXFLOW_RELAY_LIMIT_BYTES_PER_DIRECTION=%d", resources.Limit.Data)
	log.Printf("MATRIXFLOW_RELAY_LIMIT_DURATION=%s", resources.Limit.Duration)
	log.Printf("MATRIXFLOW_RELAY_MAX_CIRCUITS_PER_PEER=%d", resources.MaxCircuits)
	if acl.allowAll {
		log.Println("MATRIXFLOW_RELAY_ACL=ALLOW_ALL warning=public_relay_can_be_used_by_other_peers")
	} else {
		log.Printf("MATRIXFLOW_RELAY_ACL=ALLOW_LIST peer_count=%d", len(acl.allowed))
	}
	for _, addr := range node.Addrs() {
		log.Printf("MATRIXFLOW_RELAY_ADVERTISE=%s/p2p/%s", addr, node.ID())
	}
	if strings.TrimSpace(*publicIP) == "" {
		log.Println("MATRIXFLOW_RELAY_PUBLIC_IP=UNSET note=advertised_addresses_depend_on_auto_nat")
	}
	log.Println("MATRIXFLOW_RELAY_READY=PASS")

	<-ctx.Done()
	log.Println("MATRIXFLOW_RELAY_SHUTDOWN=REQUESTED")
}
